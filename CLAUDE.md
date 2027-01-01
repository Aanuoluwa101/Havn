# Havn — Project Context for Claude Code

Havn is a conversational apartment-search assistant for Abuja, Nigeria. This file
captures the architectural decisions already made, and why, so implementation
stays consistent with them. When in doubt, favor the reasoning below over a
"standard" or "trendier" alternative — several defaults were deliberately
rejected after evaluation, not overlooked. **This file has been revised once
already, mid-planning, because it drifted out of sync with decisions made in
conversation — keep it updated as you build, not just at the start.**

## What Havn actually is

Not another listings browser (PropView, Residity, Propatipadi, Gida already
occupy that lane, and none of them are trustworthy or advisory). Havn is an
agent that works **for the renter**, not for a single agency's leads, and it
volunteers judgment the way a knowledgeable, honest friend would — not just a
filter.

**Non-negotiable product rule:** advisory signals (commute distance, area
reputation, price/duplicate anomalies) never filter or hide a property that
matches the user's stated hard criteria (price, bedrooms, location, type).
They only annotate. If the agent silently drops a matching property because of
a soft signal, that is a bug, not a feature. This must be represented as an
explicit eval case (see Evaluation).

**Personality:** candid, direct, on the user's side. Never salesy, never
withholding a downside to keep the user "happy" with a result.

## Scope decisions for the demo — read this before assuming anything is missing

Several things were deliberately simplified to move fast. These are not
oversights — do not "helpfully" add the more complex version back in.

- **One row per property, not one row per agent listing.** Nigerian rentals
  are commonly non-exclusive (multiple agents can legitimately represent the
  same unit), and the fee stack (agency/legal %, inspection fee) can
  legitimately differ per agent even when rent doesn't. A `properties`/
  `listings` split to model that was designed and then deliberately dropped
  for the demo. Right now: **one property, one contact, one fee quote.** If
  a second agent sends the same property, that's a human decision at
  ingestion (see below), not a stored second row.
- **Duplicate/entity-resolution is manual, not automated.** At seed-data
  scale (50–150 properties), a human deciding "have I already got this one?"
  is faster and more accurate than building and tuning a similarity model.
  The ingestion script surfaces a short list of existing properties in the
  same area/rent range to jog memory — it does not auto-match or auto-merge.
- **No separate `review_queue` table.** Cross-source disagreements (text
  says one thing, the footage shows another) are surfaced as a
  `confidence_notes` field directly on the property row, read by the human
  during the same manual ingestion step above — not a separate mechanism,
  since the human is already the review step for every record.

## Stack — and why

- **Language:** Python throughout, for every layer.
- **Backend:** FastAPI. Async-friendly, which matters because most work here
  is I/O-bound LLM/API calls. Pairs naturally with Pydantic for schemas.
- **Database:** Supabase (managed Postgres + `pgvector` + object storage for
  photos/video). **Do not introduce Pinecone, Weaviate, or any dedicated
  vector DB.** At this project's data scale, a dedicated vector store adds
  an extra service, extra billing, and data-sync complexity for zero real
  benefit — pgvector comfortably handles far larger scales than this project
  will ever reach. If this decision is ever revisited, document the actual
  scale threshold that justified it; "it looks more serious" is explicitly
  not a valid reason.
- **Schema source of truth: SQLAlchemy models, not hand-run SQL.** Define
  tables once as SQLAlchemy models and create them via
  `Base.metadata.create_all(engine)`. The one exception is enabling the
  `vector` extension itself (`create extension if not exists vector;`),
  which is a one-time Postgres environment setup step run once in Supabase's
  SQL editor, not a table definition. No Alembic yet — the schema is still
  being actively shaped; add real migrations once it's stable and holds
  real data worth preserving across changes.
- **Models — decided, and not the original plan.** The intent is OpenAI
  across the board, but that account is locked out, so for now: **Groq** for
  text extraction and **Gemini** for media analysis and embeddings. Pinned in
  `havn/config.py`, which is the only place model IDs should ever appear.
  - Text extraction: `qwen/qwen3.8-27b` on Groq, for the agent's message and
    for what is said in the video alike. (qwen3.6 was pinned here first and is
    already gone from the account — Groq rotates the dev tier fast, so a 404 on
    the model ID is the expected failure; `python havn/llm/groq_client.py`
    checks it.)
  - **Structured output must be requested with `strict: true`**, over a schema
    with every property in `required` and `additionalProperties: false`
    (`_strictify` in `havn/llm/groq_client.py`). This is not a nicety: with
    `strict: false` qwen reads a listing perfectly and then answers in field
    names of its own invention (`rent_naira`, `legal_percent`), which validates
    as an all-null Extraction and silently produces empty rows. Strict mode is
    also why every optional field must be nullable rather than omitted.
  - **Every Groq call sets `max_completion_tokens`** (`MAX_OUTPUT_TOKENS` in
    `havn/llm/groq_client.py`). Groq reserves a call's whole max output
    against the per-minute output quota up front; uncapped it reserved 2,048
    against the free tier's 1,000 and refused with "Request too large", which
    no retry fixes. Real extractions use ~170–350 output tokens.
  - **Groq's free tier also caps this model at 200,000 tokens a day**, and an
    extraction costs about 3,200, so roughly 60 a day across ingestion and evals.
  - **qwen can name the wrong `area` while copying the right place into
    `location_raw`**: "Estate at Galadimawa" came back as Gwarinpa in 5 of 6 runs,
    and Piwoyi as Gwarinpa in 3 of 3. So the prompt says to copy a listed district
    when one is named, and `check_area_against_location` (`havn/confidence.py`)
    flags any remaining mismatch in `source_conflicts` for the human. It never
    corrects, which is why this is not the deleted area resolver coming back.
    Moving `location_raw` ahead of `area` in the schema was tried and did not help.
  - `Extraction` is flat: one message, one house, one set of fields — there is
    no "unit" concept. See "One listing is one house" below. (An earlier list
    of units let qwen emit the same unit twice for a fee-heavy message, which
    needed a de-duplicating validator; that went away with the list.)
  - Media analysis: `gemini-3.5-flash`, one call per listing over every video
    and photo together, audio included (see ingestion step 2). This replaced
    Whisper ASR + keyframe-scout + a qwen vision call in October 2026.
    `gemini-3.8-flash` was tried first and was overloaded — a one-word text
    reply took 160s — and the SDK retries 503s silently with backoff, which
    makes overload look like a slow model. Hence the capped retries in
    `havn/llm/gemini_client.py`. **The free tier allows only 20 requests a
    day for this model**, and every listing ingested or eval case run is one
    request — budget eval repeats against ingestion accordingly.
  - Embeddings: `gemini-embedding-2`, **truncated to 1536 dimensions, not
    its 3072 default.** The reason is pgvector, not Gemini: HNSW and IVFFlat
    indexes cap at 2000 dimensions, and CLAUDE.md plans HNSW once volume
    justifies it, so a 3072 column would permanently foreclose indexing.
    gemini-embedding-2 is a Matryoshka model, so truncation is supported —
    but truncated vectors are no longer unit-length and **must be
    re-normalised** (`havn/embedding.py`), or ranking degrades quietly.
    Documents embed as `RETRIEVAL_DOCUMENT`, queries as `RETRIEVAL_QUERY`;
    embedding a query as a document ranks measurably worse.
  - Chat agent: `openai/gpt-oss-120b` on Groq (`GROQ_AGENT_MODEL`). Not the
    extraction model, on purpose: Groq's free-tier quota (8,000 tokens a
    minute) is per model, so chatting does not starve ingestion.
  - The `vector(N)` dimension is fixed at table-creation time. Swapping
    embedding model or dimension later means re-embedding every row.
- **Agent loop:** hand-rolled tool-calling against the Claude/OpenAI SDK
  directly. **Do not add LangChain, CrewAI, or similar orchestration
  frameworks.** At the current tool count (a handful of functions), a
  framework buys no real capability and costs the ability to explain exactly
  what happens on each tool call. Optional stretch: expose the tool
  functions as an MCP server rather than inline functions.
- **Frontend:** build disposable first to validate the pipeline end-to-end.
  Replace with a real Next.js chat UI once retrieval and multi-turn refinement
  work. **The web app exists** (December 2026): FastAPI in `havn/api.py`
  (`uvicorn havn.api:app --port 8000`) and Next.js in `web/` (`npm run dev`,
  which proxies `/api/*` to the backend via `HAVN_API_URL`, so no CORS). Three
  endpoints under a browser-made `web-` session id: history, send, feedback.
  Replies go out as segments, markdown text and homes: a home is
  `cards.card_data`, laid out by React (`web/components/HomeCard.tsx`) but with
  every figure still built in Python. `cards.card` (markdown, for Gradio and the
  CLI) is built from the same data, so the two cannot drift. An effect's return
  value is its cleanup: returning `scrollIntoView(...)`, which newer browsers
  make a Promise, crashed the page on first test (`Chat.tsx`). Send streams
  NDJSON (January 2027): a `status` line as each tool starts ("Searching homes
  in Lugbe…", `api.status`, fed by `chat_turn`'s `on_tool`), then the `message`
  or an `error`. It is progress only, not token streaming: the reply still needs
  `ensure_cards` and `markers_alone` whole. A failed turn is now an `error`
  event under HTTP 200, not a 503. `next dev`'s proxy gives up after 30s and
  cuts a slow turn short; open it as `localhost`, not `127.0.0.1`, or Next
  blocks its own scripts. The Gradio page below stays until the web app has
  seen real use.
  **Chat UI exists:** `python ui/chat_app.py`, a disposable Gradio page
  that calls `run_agent` directly (FastAPI comes with Next.js). The browser
  keeps only the session id, which restores the chat after a refresh. Replies
  pass through `cards.render`, which embeds each home's video as an HTML
  `<video>` tag (Gradio's sanitiser keeps it; only `<style>` is forbidden).
  **Ingestion UI exists:** `streamlit run ui/ingest_app.py`, a disposable
  Streamlit page that calls `havn/ingest.py` directly (no FastAPI endpoints
  yet — those come with the chat backend). It holds the processed candidate
  in `session_state` so Streamlit's rerun-on-every-click never repeats the
  Gemini call. Media can be uploaded or given as local file paths, which are
  copied into the listing folder (for browser automation, which cannot use a
  file picker). Videos and photos can be watched before Process, on both tabs, so
  a listing can be rejected without spending a Gemini request. A failed media
  analysis has a Try again button (`retry_media`), which keeps the fields and any
  hand edits and refreshes only what the video may reach. Review fields are editable: an edit goes through
  `edit_candidate`, which re-derives the move-in total, notes and embedding
  text in Python (the model is never asked to recompute) and records
  `edited_by_hand` in `confidence_notes`. Media uploads to Storage happen in
  `persist`, after the save decision, in the CLI and the UI alike.
- **Deployment:** done in December 2026: the FastAPI backend on Render, the
  Next.js frontend on Vercel; Supabase covers DB + storage, Langfuse Cloud the
  tracing. **Render belongs in Frankfurt, next to the database** (Supabase
  `eu-west-1`, Ireland): from Oregon each database session cost ~0.5s, and a
  search turn opens about nine, so more time went on round trips than on the
  models. Vercel's `HAVN_API_URL` is read at build time: change it, then
  redeploy. `GET|HEAD /api/health` runs `select 1`, for an uptime pinger: Render's
  free instance sleeps after 15 minutes idle (the next request waits 30-60s), and
  Supabase pauses a project after a week unused (the app then 500s).
- **Geocoding:** Nominatim (OpenStreetMap, free, self-hosted) as the default,
  since Nigerian addresses are often informal/landmark-based ("Trademoore
  Estate phase 3", "peace village Catholic Church"). Escalate to Google's
  Geocoding API only for addresses Nominatim can't resolve confidently
  (Google retired its flat $200/mo credit in March 2025 — budget
  per-request).
- **Commute data:** Google Maps Distance Matrix API, called lazily per query
  (workplace × specific property being shown), never precomputed against
  the whole catalog.
- **Scheduling:** `https://wa.me/<number>?text=<encoded message>` deep
  links. **Do not integrate the WhatsApp Business API for v1** — Meta
  business verification buys nothing this project needs at this stage. If
  native two-way WhatsApp chat is ever wanted for a demo, use Twilio's
  Sandbox (no verification, but sandbox-joined users only). Do not use
  unofficial libraries (e.g. Baileys) — ToS/ban risk.

## Data sources for seed data

Two sources, handled very differently — don't force one pipeline for both:

- **WhatsApp agent videos/messages** — free-text, inconsistent money
  formatting ("1.3m" / "500k" / "#900,000"), informal locations, a real fee
  stack buried in the text (caution fee, "AL"/"A&L"/"A/L" agency-legal %,
  inspection fee, service charge). Needs the full extraction pipeline below.
  **One listing is one house.** A message offering several ("2 units of
  selfcon available", seed listing 8) is deliberately not handled: the houses
  can differ — listing 8's video shows two noticeably different self-contains
  — and one media analysis over two houses would blend them into one. It is
  rare, so the code does not detect or split it; whoever prepares the folder
  is responsible for splitting it into one folder per house, each with its
  own trimmed video and its own message.
  Some carry an explicit eligibility constraint (e.g. "female client
  needed") — capture as `eligibility_notes`, surface plainly, don't drop it.
- **Nigeria Property Centre (nigeriapropertycentre.com)**, small volume only
  ("a couple of listings" to enrich the seed set) — already structured, so
  this needs a light scraper/field-mapper, not the LLM extraction pipeline.
  Check robots.txt first, keep request volume and frequency low, tag
  `source: nigeriapropertycentre` distinctly from `source: whatsapp_agent`.

## Data flow: process once, cache forever

**Nothing expensive runs at chat time.** Vision tagging, audio transcription,
geocoding, and area-profile generation all happen once, at ingestion or on a
periodic batch schedule, and get cached in Postgres. The chat agent only ever
reads already-processed, structured data. If a design ever has the chat loop
re-running a vision or search call per turn, that's a regression — flag it.

### Ingestion pipeline (per property, once, human-in-the-loop)

Ingestion is a manual-trigger CLI script/notebook, not an automated crawler,
given the manual dedup decision above. Flow:

1. **Text extraction:** parse the agent's message into the schema below via
   structured-output tool-calling, with the model returning typed numbers (it
   normalises "1.3m", "AL 25%" and obfuscated text; it computes nothing — see
   "The model normalises; Python computes" below). **The message is required
   and is the only source for every field.** In code this call runs after
   step 2, because what was said in the video rides along as context — see
   step 3.
2. **Media analysis — one Gemini call over all of a listing's videos and
   photos together** (`havn/media.py`), not one call per file merged in
   Python. One call can tell that a photo and the video show the same room
   (no double-counted bedrooms or ACs), can report when staged photos and the
   walk-through disagree, and is asked outright whether the photos show a
   different unit from the video — a scam pattern a Python merge would bury.
   It returns two things, kept strictly apart:
   - **SAID:** a verbatim transcript plus any on-screen text, kept as
     separate fields. Context only — see step 3.
   - **SEEN:** room by room (type judged from contents, so a self-contain's
     single room is `combined_room`, not a sitting room), floor, ceiling
     (always, or `not_seen`), walls, fittings, plus unit-level finish,
     completion state, occupancy, counts, and `newness` (never lived in /
     recently renovated / previously occupied, with `newness_evidence`).
     Every observation cites its source (`video 1 @ 01:23`, `photo 3`).
     `agent_claims_new` records separately whether the agent *said* it was
     new, so step 5 can flag "agent says new, footage shows wear".
   - **Defects need evidence:** each concern carries what is visible, where,
     and a certainty (`clear` / `possible`). Only `clear` ones are meant for
     renters; `possible` ones are for the human at review. Requiring concrete
     evidence is the main lever against invented defects — the first prompt
     reported packaging in a half-finished unit as "rubbish", a fence as a
     gated compound, and an occupant's blue lighting as damp.
   - **Gemini never sees the agent's message.** Knowing "it's a self-contain"
     would help it label rooms and would also bias what it reports seeing,
     which defeats the cross-check in step 5.

   Stored as one `media_tags` JSONB (not separate photo/video columns — each
   observation already cites its source) plus `video_transcript`. Cache the
   result; never re-analyse at chat time.
3. **What was said is unverified context for step 1, never a source.**
   Walk-through narration is mostly hype ("really standard"), and a fact only
   said out loud is one nobody committed to in writing. The transcript and
   on-screen text are appended to the step-1 call, labelled as unverified,
   and the model may use them for exactly two things: `context_conflicts`
   (the video contradicts the message on a hard fact — reaches
   `confidence_notes`) and `other_notes` (things a camera cannot show that a
   renter might weigh — "Agent says it is close to schools" — stored in their
   own column, worded as the agent's claim, and embedded). Nothing from the
   video fills a field, `features` included: the first version let "2 air
   conditioners" from the speech leak into `features`, which is why the
   prompt now names that case. This replaced a separate extraction of the
   speech compared field by field, in October 2026.
4. **Geocoding:** once, cached (see Stack).
5. **Cross-reference for confidence, not for blocking:** compare the message
   (and the agent's spoken "it's new") against what the media shows, and add
   the `context_conflicts` from step 3. Where they agree, no action needed.
   Where they genuinely conflict (e.g. text says 3-bedroom, footage shows 2),
   write a short note into `confidence_notes` — this is surfaced to the human
   at the manual-review step below, not auto-resolved.
6. **Compute `total_move_in_cost` in Python**, never in the model, from
   whatever fee fields are actually present (rent + caution_fee +
   agency_legal_pct × rent + inspection_fee + one-off other fees). Leave out
   recurring fees (service charge, management fee) and fees named without an
   amount ("ESC TBD") — note each exclusion in `confidence_notes` rather than
   guessing a number. Where the source states its own total, compare the two
   and write the gap into `confidence_notes`; a disagreement is a flag for the
   human at step 8, not a failure.
7. **Cost tiering, applied throughout:** cheap/fast model or free tool first
   (Nominatim, a small model); escalate to a stronger/paid option only for
   genuinely ambiguous or low-confidence cases.
8. **Human decision point:** script prints the extracted summary plus
   `confidence_notes`, plus a short list of existing properties in the same
   area/rent range. Human confirms: new property, or update to an existing
   one (e.g. a second agent's message about a property already in the
   table). Insert or update accordingly.

### Area-profile advisory (researched at ingestion, not live per chat turn)

**Do not do live web search per chat turn for neighborhood questions** -- slow,
costs a call every time, and non-deterministic. Research happens when ingestion
brings a listing to a place we have nothing recent on, and a human approves the
findings before they go live. This replaced a monthly batch over every district
in November 2026: it only researches places that have listings, and it picks up
the street or estate the listing names. **For now the research step is manual**
(a Claude Code session drafts `area_research/<area>.json`, the human checks it);
the script comes when that gets tedious. Built in November 2026 (`havn/places.py`):
a draft goes live with `python -m havn.places load <draft>`, which refuses one
with no `curated_by`; `python -m havn.places unsearched` lists what is waiting for
research. Places on existing rows came from a checked backfill
(`area_research/places_backfill.json`, applied with `python -m havn.places
backfill`, which refuses one with no `checked_by`). As of 12 November 2026 all 13
districts with listings are live; nine places are still unresearched (six of
them in Lugbe, added by the backfill).

- **Findings belong to a place, not a listing.** Three Lugbe homes must not mean
  three rounds of research, conflicting answers and three rows to correct.
- **Each district keeps a list of places**, the district itself included:
  `area_profiles.places`, JSONB `[{"name", "searched_on"}]`. `searched_on` is
  null until that place has been researched, so "searched and found nothing"
  stays distinct from "never looked". It is per place, not per topic: a place is
  researched across every topic in one sitting. A row's place dates and findings
  count only once `curated_at` is set: ingestion creates the row early, just to
  hold the place list.
- **Every finding names exactly one place from that list** (`place`, which
  replaced a free-text `scope`), so picking findings for a place is an exact
  match and one estate's flooding is never told as the whole district's. A
  finding about two places is stored twice.
- **Each property stores its places** (`properties.places`, `ARRAY(Text)`, names
  from the district's list). Extraction suggests them from the message
  (`Extraction.places`, in the source's words), using examples taken from
  listings that are not eval cases, and the extraction eval scores them as a set.
  At review the human picks each in a multiselect of the district's places (a
  different spelling of a known place is just picked; the CLI asks for a
  comma-separated list) or types a new one. Picking a spelling is not recorded in
  `edited_by_hand`: it is the review working, not the model failing. A new place
  joins the list unsearched, in `persist`, so a discarded listing queues nothing. Unsearched places are researched in a batch, e.g. at the
  end of the day. Kept on the property because the human already did the
  matching at review; guessing it again from `location_raw` on every chat turn
  could only be worse.
- **`places` never filters.** `search_properties` does not take it, so it cannot
  hide a home. "Von Road" in a query still filters by `area` and ranks by embedding.
- **The agent decides when to read findings**: `get_area_profile(area, places?,
  topics?)` returns findings for the given places plus the district-wide ones,
  each labelled with its place, and `known_places` with their `searched_on`.
  Tool results are not replayed, so it re-reads when a later turn needs it
  (a database read, no model call). What must not depend on the agent remembering
  is in code: each `search_properties` result carries a short `area_info` hint built
  from the listing's places (`"Trademore Estate": "3 findings"`,
  `"Seman Estate": "not researched yet"`), so it knows when it has notes to offer.
  **Area findings are offered, never volunteered** (decided November 2026): when a
  home shown has findings, the reply ends with one generic offer ("I also have
  some notes on the area -- want them?"), naming no topics, and findings are read
  only once the renter asks. The hint carries no topics for that reason. The tool's result also spells out what "found nothing" and "not
  researched" mean (`found_nothing_means`, `meaning`): the first test run told a
  renter "no evidence that Seman Estate has been flooded", and a prompt rule
  alone did not stop it.
- **The agent matches a typed place name against `known_places`** ("is trade
  more okay?"). No fuzzy matching in code. No match means "I haven't researched
  that place", plus what is known about the district. Findings for other places
  in the district are left out unless the renter asks about the wider area. When
  district-wide findings are mixed into talk about a place, each stays labelled:
  "reported on your street" vs "reported elsewhere in Lugbe".
- **No summary step, and no embeddings.** `area = 'Lugbe'` finds every finding
  exactly, where similar wording would not mean nearby. The chat model writes its
  answer from the findings themselves: a stored or generated summary costs a call
  and drops the hedging and dates. `area_profiles.summary` stays empty for now.
- **Finding nothing is not good news.** Topics are flooding, power, roads,
  security, network, water, and (proposed) demolition. A topic with no finding is
  "I found nothing on this", never "no issues": news covers incidents, and a quiet
  street may just be unreported.
- **Search for good news too.** The first Lugbe draft was all bad news because
  every search asked about a problem ("flooding", "kidnapping", "blackout"). Each
  topic is searched both ways (a road finished, a police post opened, a feeder
  upgraded). Property sites and estate brochures stay out: they are written to sell.
- **People, not only news.** Forums (Nairaland, Reddit, X) cover lived detail
  news never reports: power hours on a street, whether it floods every year.
  They are `source_type: "forum_post"`, told as one person's account with its
  date. The research tools cannot read them (Nairaland returns 403 to the page
  reader, Reddit is blocked to the search tool), so the human pastes threads.
- **Hedge, attribute, cite.** Complaints skew over-represented online. Each finding
  says who said it and when, and carries `source_type`, `source_url` and `as_of`
  (the article's own date: some sites print today's date on old stories). Security
  reports are incidents, not rates, so districts are never ranked against each other.
- **A place is re-researched once its `searched_on` is over six months old**,
  when a new listing arrives in it, and the agent always quotes a finding's date.
  A place with no new listings needs a refresh by hand.
- **Chat eval cases** (now cases 3–6 and 18 in `evals/cases/chat.json`): showing
  the Trademore listing must offer area notes without naming them, and taking up
  the offer must give its flooding with the right date; asking
  about an unresearched place must get "I haven't researched that", never "no
  issues"; a home elsewhere in the district must never be called "near" a named
  place. A rolled-back test run in November 2026 got the second right and the
  first only partly: it invented a "research date 2024-06-11" and added "plans
  remain" to the demolition finding, and an earlier run called a Chika home "near
  Trademore".
- Researched web pages are untrusted input, the same as an agent's message. The
  human approval is the gate; nothing from a page reaches chat without it.

## Trust / anomaly layer

Lightweight and inference-based, not identity verification (a much bigger,
different product — see Mushrooms.ng for that heavier lift). This is
unaffected by the one-property-one-listing simplification: it compares
across *different* property rows, not agents within one property. Compare
photo/video similarity across rows to catch the same unit (or images)
appearing under different purported locations or prices — a known scam
pattern here, especially tied to inspection fees charged on properties that
turn out not to be real or already gone. Flag price outliers via basic stats
(e.g. z-score) against comparable properties in the same area and bedroom
count. Surface as inline notes in the chat response, not a separate screen.

## Database (Supabase / Postgres)

Single table for the demo. All fields on one row:

```python
class Property(Base):
    __tablename__ = "properties"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code = Column(Integer, Identity(always=True), unique=True)  # the readable ref: 14 is "H14", see Agent tools
    bedrooms = Column(Integer)
    property_type = Column(String)          # controlled vocabulary: "self_contain", "flat", etc. (havn/vocab.py) — not free text; size lives in `bedrooms`, never in the type
    area = Column(String)                   # canonical district, e.g. "Lugbe"
    location_raw = Column(Text)
    places = Column(ARRAY(Text))            # named places from the district's list, chosen at review; never a filter (see Area-profile advisory)
    lat = Column(Numeric)
    lng = Column(Numeric)
    rent = Column(Numeric)
    caution_fee = Column(Numeric)
    agency_legal_pct = Column(Numeric)      # combined agency+legal, as a % of rent
    service_charge = Column(Numeric)
    management_fee = Column(Numeric)        # kept separate from service charge
    management_fee_is_percent = Column(Boolean, default=False)   # "Management fee 5%" is real
    inspection_fee = Column(Numeric)
    other_fees = Column(Numeric)            # see below — everything outside the named fees, summed
    other_fees_note = Column(Text)          # the agent's own wording, e.g. "security levy 100k"
    other_fees_recurring = Column(Boolean, default=False)
    stated_total_package = Column(Numeric)  # the agent's own total, when stated — stored, not resolved
    total_move_in_cost = Column(Numeric)    # derived, see ingestion step 6
    eligibility_notes = Column(Text)
    other_notes = Column(ARRAY(Text))       # unverified points from the video a camera can't show ("Agent says near schools"), see ingestion step 3
    contact_number = Column(String)
    source = Column(String, default="whatsapp_agent")  # or "nigeriapropertycentre"
    source_ref = Column(String)             # which input produced this row, e.g. "listings/7"
    raw_description = Column(Text)
    photo_urls = Column(ARRAY(Text))
    video_urls = Column(ARRAY(Text))        # array — a property can have more than one video
    video_transcript = Column(Text)         # speech + on-screen text, verbatim
    media_tags = Column(JSONB)              # one MediaAnalysis over all photos and videos, see ingestion step 2
    embedding_text = Column(Text)           # the constructed text that was actually embedded — store this, not just the vector, or you can't debug a bad match
    embedding = Column(Vector(1536))        # gemini-embedding-2 truncated to 1536 — see Stack for why not 3072
    confidence_notes = Column(JSONB)
    created_at = Column(TIMESTAMP, default=datetime.datetime.utcnow)
```

**`other_fees` — a number plus a note, not a JSONB blob.** The named fee
columns cover what appears consistently. Real messages also carry a long tail:
"Security Levy 100k", "(PVC)". A JSONB dict keyed per fee name was the earlier
design and was dropped: at seed scale the tail is one line of text per listing,
and step 6 only ever needs a number and a recurring flag. So the tail is summed
into `other_fees`, the agent's own wording is kept in `other_fees_note`, and
`other_fees_recurring` is what step 6 reads to decide inclusion in
`total_move_in_cost`. Management fee earned its own column instead — it recurs
like a service charge but is a distinct charge, and it is often quoted as a
percentage, which `management_fee_is_percent` records.

**`stated_total_package` is stored, never resolved.** When an agent quotes
their own "TOTAL PACKAGE", it usually folds in recurring fees our move-in total
excludes — but it can also just be wrong arithmetic. Both are worth knowing, so
the agent's figure is stored next to ours and any gap beyond rounding becomes a
`confidence_notes` flag for the human at review.

**Fee vocabulary seen in the wild**, all normalised by the extraction model:
`SC` / `ESC` = service charge; `A/L`, `AL`, `A&L`, `Agent/Legal` = combined
agency+legal %; agency and legal are sometimes listed as separate lines and are
summed, and the split is not preserved. `TBD` / "Applies" means the fee exists
but the amount is unstated — a distinct state from "no such fee", and one that
must reach `confidence_notes` rather than being guessed at. It is carried as
`unstated_fees` on the extraction (a list of field names), which keeps the
money columns strictly numeric and leaves no sentinel to leak into Postgres.

**The model normalises; Python computes. This line moved, deliberately.** The
earlier design had a deterministic pre-pass (`havn/normalize.py`): NFKD
de-obfuscation of look-alike Unicode ("MÂŚŠÏVĚ 1BĒÐŘÓÒMș for ŘÉÑŤ"), plus regex
money and percent parsing, with the model only choosing *which field* a number
belonged to. That module is **deleted**, and so is the alias/fuzzy area
resolver that sat in `havn/vocab.py`. The reason is not that regexes are
unfashionable: it is that every new way an agent types a fee — or spells an
estate — needed a new pattern, and the enumeration never converged. Reading
"1.3m", "#900,000", "AL 25%", "Legal 10% + Agency 10%" and emoji-padded
obfuscation is exactly the variance a model absorbs without being told the
cases in advance.

What the model must **never** do is arithmetic. Extraction returns typed
numbers only — no totals, no percentage applied to rent, no fees added
together. `total_move_in_cost` is plain Python over those numbers in
`havn/fees.py`, so no figure a renter budgets against depends on a model
summing correctly. Asking for fields and the total in one call, and trusting
the number that comes back, is the specific mistake this split exists to
prevent.

`location_raw` is the one place Python still undoes obfuscation
(`plain_letters` in `havn/extract.py`), because renters read it and geocoding and
area research search on it, and the model managed it only one run in three. It
reads each character's Unicode name, so there is no pattern list to grow.

**Ingestion input layout — one listing per run.** `python -m havn.ingest
<folder>` processes a single listing; there is no batch discovery, because a
listing is the unit a human reviews and the unit a future dashboard will hand
over. The folder holds the agent's message as exactly one `.txt` (required —
it is the only source for price and fees), any number of videos and photos (the first 10 photos are
analysed), and an optional `contact.txt` — none of the seed messages contain a
number and they all came through one agent, so `DEFAULT_CONTACT_NUMBER` in
`havn/config.py` applies unless a folder overrides it. Subfolders are ignored.
`source_ref` records which folder produced a row, so a re-run is
distinguishable from a genuinely new property at the human review step.

`messages`: the chat history, one row per user or assistant message, keyed on
`session_id` (see Agent tools). An assistant row also keeps `trace_id`, its
turn's Langfuse trace, so renter feedback can be scored on it (hand ALTER,
December 2026; older rows are null and cannot be rated).

`area_profiles`: separate table, one row per named district, human-approved,
with place/source/date on each signal in `signals`, and the district's place
list in `places` — a distinct table since it's not per-property data (see
Area-profile advisory). Both `places` columns were added by hand ALTER in
November 2026 (`create_all` does not add columns to existing tables).

Storage: one public Supabase Storage bucket (`property-media`) for photos
and video. Public read is fine for a demo with no sensitive media content —
no signed URLs needed yet.

Connect via a direct Postgres connection string for anything touching
`properties` (raw SQL / SQLAlchemy, needed for the `<->` vector operator);
use the `supabase-py` client only for Storage uploads.

## Search — how a query actually flows

One user message can split into two different query types against the same
table, in one call:

```sql
SELECT * FROM properties
WHERE bedrooms = 2 AND area = 'Jabi' AND rent <= 2500000
ORDER BY embedding <-> query_embedding
LIMIT 5;
```

`WHERE` handles hard constraints (bedrooms, area, rent) — cheap, exact,
normal SQL. `ORDER BY ... <->` ranks whatever survives the filter by
similarity to the *soft* preferences in the message (e.g. "modern finish"),
turned into a vector and compared against each row's `embedding` using
pgvector's distance operator — this only works because `embedding` was
already generated at ingestion from `embedding_text`, never computed at
chat time. Multi-turn refinement ("show me cheaper") re-runs this same tool
with adjusted parameters read from conversation history — no separate
"refine" tool needed. "More like the third one" reuses that property's own
stored embedding as the query vector instead of generating a new one from
text — search-by-example, works because every row lives in the same
embedding space.

No index on `embedding` yet (plain scan is fine at seed-data scale) — add
HNSW indexing and a composite index on `(bedrooms, area, rent)` only once
real usage volume justifies it, not ahead of need.

## Agent tools (hand-rolled, not framework-mediated)

**Built so far:** the loop (`havn/agent.py`, `python -m havn.agent` to chat in
the terminal) and the first two tools (`havn/tools.py`). Decisions made with it:

- **Conversation lives server-side, as text only**, in the `messages` table.
  `run_agent(session_id, text)` replays the last 20 messages and returns the
  reply; the user message and reply are saved together only once the reply
  succeeds, so a failed call leaves nothing behind. It started client-side and
  moved in November 2026, mainly to see what testers actually said:
  `tool_call_log` records searches, not the renter's words or the agent's
  replies. There are no accounts; a session is a random id. Tool calls and
  results are not replayed, so every property mention carries its **ref**,
  `H` plus the row's `code` (`H14`) — the text is all a later turn has to
  resolve "the second one". `code` is a Postgres identity column, the same home
  in every chat, never reused. It replaced six hex characters of the UUID
  (`#c2a681`), which renters found hard to type, by hand ALTER in November 2026
  (existing rows numbered by `created_at`). A per-chat numbering (1, 2, 3) was
  considered and rejected: it needs a stored mapping per session.
- **Budget means yearly rent** (`max_rent`); "all-in" / "upfront" switches to
  `max_move_in_total`.
- **An unknown hard field is shown, not dropped.** Every hard filter also
  admits NULL, and the card lists the field under `not_stated`. A bare SQL
  comparison would silently drop the row — the non-negotiable rule again.
- **Homes are shown as cards built in code** (`havn/cards.py`), not written by
  the model: the agent writes `[[H14]]` and the display swaps it for the card.
  Agents in real life send the video first, so the card is, in order: title (ref,
  size, type, first place, district), rent and move-in breakdown, the video (or
  up to 4 photos), the media `summary`, fee heads-ups, the landlord's conditions,
  and what the listing does not state. Any home a search returned that the reply
  has no marker for gets its card appended (`ensure_cards`), so the
  never-hide rule is enforced in code. `messages` stores the markers, not the
  cards: replaying cards every turn would outgrow the per-minute quota, so a card
  is rendered at display time from the row as it is then. Missing cards go
  right after the reply's last card, so a closing line stays last.
- **The model gets one line per home already shown** (`cards.shown_homes_note`,
  added in `run_agent` as a system note after the history): `H4 · Self-contain
  at Von Road, Lugbe · rent ₦800,000 · move-in ₦1,015,000`, read from the row at
  replay time. Bare markers left the next turn unable to resolve "the Von Road
  one" or "the cheapest". About 25 tokens a home. **Not inside the replayed
  replies:** that was tried first, and the model copied the line after its own
  markers, so renters saw it under each card. The model imitates the shape of
  its past replies, so those stay bare markers; `markers_alone` also drops any
  text after a marker on its own line, before saving, rendering and replay. Replaying full tool results was rejected for now:
  ~1,000 tokens a search against 8,000 a minute, stale figures, and `messages`
  would have to store tool calls. Fall-back if evals show it is still short of
  context: full tool results for the last turn only.
- **Heads-ups are fees only, and a whitelist** (`cards.fee_notes`):
  `fee_exclusions` and the stated-total gap. `clear` defects and
  agent-says-new-but-footage-shows-wear (`tools.footage_concerns`) are given only
  when the renter asks what a home looks like, from `get_property_details`: the
  renter can watch the video. `possible` defects, `edited_by_hand`,
  `source_conflicts` and geocoding notes stay with the human reviewer.
- **Seven property types, each with its wordings** (`PROPERTY_TYPE_WORDINGS` in
  `havn/vocab.py`): `self_contain`, `flat`, `boys_quarters`, `shared`,
  `bungalow`, `duplex`, `other`. Replaced 18 overlapping types in November 2026,
  after extraction stored one-bedroom flats as `mini_flat` while the agent
  searched `flat_apartment` with bedrooms=1, silently hiding matching homes.
  "A house" means any home, not bungalow + duplex: that rule made "houses in
  Dawaki" find nothing, with four flats listed (November 2026). And a typed
  search that finds nothing returns `other_types_matching` (the counts with no
  type filter), so an over-narrow type can't read as "nothing in this area".
  The same chat also carried bedrooms=1 from a Lugbe search into Dawaki and
  offered "a nearby district", so the prompt now says a new area or "any" starts
  a fresh search, and names the nearby phrasings it must not use. Both are prompt
  rules only, and want a chat eval case.
  Extraction and search read the same mapping, so they land on the same word.
  Size is `bedrooms`, never a type. To teach it a new term, add a wording. The
  price paid: "detached" vs "terrace" is no longer a hard filter.
- **A self-contain search also includes BQs, one way only** (`ALSO_MATCHES`),
  in code because the agent forgetting would hide homes. BQs are always stored
  as `boys_quarters`, and the card's title says so ("Boys' quarters (BQ)").
- **Area talk only from `get_area_profile`; no commutes or contact yet** — the
  system prompt makes the agent say so rather than answer from general knowledge.
- Every naira figure the agent quotes, agency/legal as an amount included, is
  computed in `tools.py`; the prompt forbids the agent its own arithmetic.

- `search_properties` — structured filter + vector re-rank over `properties`
  (see Search above).
- `get_property_details`
- `get_commute_estimate` — **tool call, not RAG.** Deterministic API lookup
  (Distance Matrix), not retrieval over unstructured text. Keep the
  terminology precise in code and docs.
- `get_area_profile(area, places?, topics?)` — **this one is the actual
  RAG-shaped piece** — reads the human-approved `area_profiles` row for a
  district, by exact match; the agent decides when to call it.
- `flag_similar_properties` — duplicate/anomaly detection across property
  rows (see Trust / anomaly layer).
- `draft_handoff_message` — returns a wa.me link with a pre-filled message;
  never sends anything itself.

## Build order

0. Seed data — real listings from WhatsApp agent contacts, enriched with a
   small number from Nigeria Property Centre. No ingestion code before data
   is in hand.
1. SQLAlchemy models + Supabase connection; enable `pgvector` once by hand.
2. Manual ingestion script (extraction pipeline + human confirm/insert step
   described above) — get real seed properties into the table.
3. `search_properties` + backend agent loop with the tool set above.
4. Disposable frontend (prove retrieval + refinement work) → real Next.js
   frontend.
5. Commute advisory (cheap, deterministic — ship before area-profile).
6. Trust/anomaly layer.
7. Area-profile advisory (needs real curation time — can slip if tight).
   Started ahead of 5 and 6 in November 2026. Built (places, loader, tool, card
   hints); all 13 districts with listings are live.
8. Scheduling handoff (wa.me).
9. Evaluation harness — should be running from early on, not bolted on.
10. Deployment. Done in December 2026 (backend on Render, frontend on Vercel).

## Evaluation

- **Ingestion evals exist** (`python -m evals.run extraction|media`, see the
  docstring in `evals/run.py`). One case file per listing per suite,
  `evals/cases/<suite>/<n>.json`, committed, holding `inputs` (written by
  the script), `expected` (hand-written ground truth), `confirmed`, and
  `observed` — every run ever, appended, with run id, model, prompt hash,
  settings, an inputs hash and the raw output. Design decisions:
  - **Scores are never stored.** Every report re-scores all recorded outputs
    against the current `expected`, so fixing a label fixes the history.
    `--report` does this without calling a model.
  - **`confirmed` is all or nothing, per case.** Only confirmed cases count;
    the rest are shown, not counted. Expected values are often pre-filled
    from a model run (`--prefill`), and a half-checked case is exactly where
    an unnoticed model mistake becomes ground truth.
  - **Extraction inputs are the media case's *expected* transcript and
    on-screen text** (once that case is confirmed), not Gemini's, so
    extraction is tested on its own and costs no Gemini quota.
  - **Media labels record what a human saw in the footage**, never what the
    agent's message claims, and assert only chosen fields (a field left out
    is unscored; null means must be null). Free text is checked by keywords
    (`must_mention` / `must_not_mention`) or fuzzy match, not exact equality.
  - Every prompt version is saved under `evals/prompts/<suite>/<hash>.txt`.
    The media prompt behind the first recorded media run (`b9c56543`) was
    not kept.
- **Chat evals exist** (`python -m evals.chat`, built November 2026; the
  docstring in `evals/chat.py` lists every check). 20 cases in
  `evals/cases/chat.json`, committed, each a scripted conversation run through
  the real `run_agent`. Decisions:
  - **Recorded as Langfuse experiments**, not in the case file like ingestion:
    each run first upserts the cases into the Langfuse dataset `havn-chat`, then
    runs them, so runs (model, prompt hash, listing count in the metadata) are
    compared in Langfuse's UI next to their traces.
  - **Code checks where possible** (search arguments, cards shown, tools called,
    banned or required words), scored as `checks`; an LLM judge only for wording
    (`judge`), `GROQ_JUDGE_MODEL`: qwen, a different family from the agent.
  - **Same `confirmed` rule as ingestion**: only confirmed cases run unless `--all`.
  - **Real tables, `eval-` session ids**: the history replay is under test too,
    and eval rows are easy to filter out.
  - Expected homes depend on the catalogue (51 homes when written): a new
    listing in an area can break a case for the wrong reason, so re-check the
    labels after ingestion.
- **Renter feedback** (web app, December 2026): 👍/👎 under each reply, then an
  optional comment. It becomes the Langfuse score `user_feedback` (boolean, with
  the comment) on that turn's trace, id `feedback-<message id>`, so a change of
  mind or an added comment replaces the score instead of adding one. With
  tracing off Langfuse hands out an all-zero trace id; `chat_turn` stores none
  then, and the API refuses feedback on that reply (409).
- Required eval case: a property matching all hard criteria but with poor
  advisory signals (far commute, so-so area profile) must still appear, with
  the note attached — never silently filtered. (Chat case 3; no commute yet.)
- Wire the eval suite into `pytest` + GitHub Actions.
- Chat turns are also traced to Langfuse, with an estimated cost
  (`PRICES_PER_MILLION_USD` in `havn/config.py`; Langfuse sums tokens but not
  cost, so `cost_details` carries its own `total`). `tool_call_log` covers tools; `model_call_log` holds tokens
  (cached ones separately), latency and any error for every chat model call, failed ones included.
  Both are written by one background thread (`agent._log_writer`), so the reply
  never waits on a log write; `created_at` is the call's time, not the write's.
  Ingestion's model calls are not logged there yet.

## Naming

The product is **Havn** — not "HavnAI" or any "-AI" suffix, anywhere: repo
name, package name, UI, docs. The AI is an implementation detail; put that
context in the README/tagline, not welded onto the name.