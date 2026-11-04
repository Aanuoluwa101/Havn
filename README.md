# Havn

A conversational apartment-search assistant for Abuja, Nigeria — an agent that
works for the renter rather than for an agency's lead flow, and that volunteers
judgment the way a knowledgeable friend would.

This README covers the **ingestion pipeline**: how raw agent messages,
walk-through videos and photos become finished rows in Postgres. For product and
architecture decisions (and the reasoning behind them), read `CLAUDE.md`.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
cp .env.example .env                                      # then fill it in
```

Two things are done by hand, once, and are not the script's job:

1. In Supabase's SQL editor: `create extension if not exists vector;`
2. Create the public `property-media` storage bucket.

Then create the tables from the SQLAlchemy models — they are the schema's
source of truth, and nothing else should ever create a table:

```bash
python scripts/create_tables.py
```

## Running ingestion

Ingestion is a manual-trigger, human-in-the-loop script, not a crawler. At
seed-data scale a human deciding "have I already got this one?" is faster and
more accurate than a similarity model, so the script does all the expensive
work once, lays the result out, and then asks. It runs on **one listing at a
time**: point it at the folder holding that listing's files.

```bash
python -m havn.ingest listings/7                # process, review, write
python -m havn.ingest listings/7 --dry-run      # process and display, write nothing
python -m havn.ingest listings/7 --skip-media   # message text only, no media analysis
```

`--dry-run` skips the storage upload, the embedding call and the database
write, but still runs (and pays for) the extraction and media analysis.

Or in the browser, which does the same thing with a review screen you can edit
and a button per footage concern that plays the video at that moment:

```bash
streamlit run ui/ingest_app.py
```

Paste the message, drop in the videos and photos, and press Process (or pick an
existing `listings/` folder). New uploads are saved as `listings/<n>/`, so the
CLI and the evals can use the same listing. A hand edit re-computes the
move-in total and is recorded in `confidence_notes` as `edited_by_hand`.

In both, media is uploaded to Storage only when you save: skipping or
discarding leaves nothing in the bucket.

### Input layout

One folder per listing, anywhere on disk:

```
7.txt          the agent's message        (required: the only source for price and fees)
*.mp4, *.mov   walk-through videos        (any number)
*.jpg, *.png   photos                     (any number; the first 10 are analysed)
contact.txt    the agent's phone number   (optional)
```

Subfolders are ignored. The media analysis is also written to
`media_analysis.json` in the folder so you can read it; it is never read back.

### Where the line sits

The model reads and normalises; Python computes. Extraction returns **typed
numbers only** — "1.3m" becomes `1300000`, "Legal 10% + Agency 10%" becomes
`agency_legal_pct: 20` — and never a total. `total_move_in_cost` is plain
arithmetic over those numbers in `havn/fees.py`, so no sum depends on a model
getting addition right. Where the source states its own total, the two are
compared and any gap becomes a `confidence_notes` flag for you at review.

That is also why there is no text-cleaning layer any more: enumerating every
way an agent might type a fee was what made the old regex pass brittle.

### What happens per listing

| Step | What runs | Cached where |
| --- | --- | --- |
| 1 | One Gemini call over every video and photo: verbatim speech and on-screen text, plus what is seen, room by room, each observation citing its source | `video_transcript`, `media_tags` |
| 2 | Structured extraction (Groq) of the message: messy text in, typed numbers out. What was said in the video rides along as unverified context: it never fills a field, but can flag a contradiction or add a note a camera can't show ("Agent says it is near schools") | `raw_description`, `other_notes` |
| 4 | Geocode (Nominatim, escalating to Google) | `lat`, `lng` |
| 5 | Cross-reference the message (and the agent's "it's new") against the footage | `confidence_notes` |
| 6 | Compute the move-in total in Python, noting every exclusion, and cross-check the agent's stated total | `total_move_in_cost` |
| 7 | Build and embed `embedding_text` | `embedding_text`, `embedding` |
| 8 | Show the human the summary, the notes, and possible duplicates | — |

**Nothing here runs at chat time.** The chat agent reads finished rows only. A
design that re-runs media analysis or geocoding per conversational turn is a
regression.

## What the script will not do

- **It will not auto-merge duplicates.** Step 8 lists existing properties in
  the same area and rent range purely to jog your memory; you decide new vs.
  update. Nothing is matched automatically.
- **It will not guess a missing number.** A fee named without an amount
  ("Caution TBD", "INSPECTION FEE Applies") is excluded from
  `total_move_in_cost` and the exclusion is written into `confidence_notes`.
- **It will not resolve a source conflict.** If the text says 3 bedrooms and
  the agent says 2 on camera, or the footage shows only 2, both are recorded
  and you are told. This is why there
  is no separate `review_queue` table — you are the review step for every row.
- **It will not drop a property for looking bad.** Advisory signals annotate;
  they never filter.

## Tests

```bash
python -m pytest tests/
```

The unit tests cover the half of the pipeline the model is deliberately not
allowed to touch — the fee arithmetic, the inclusion/exclusion rules, the
cross-check against an agent's stated total, and the source-conflict notes —
using numbers taken verbatim from the seed listings. They make no network calls.

Reading messy text ("1.3m", "A/L 25%", "MÂŚŠÏVĚ 1BĒÐŘÓÒMs") is the model's job and
needs a real call, so it belongs in the eval suite against the seed listings
rather than in unit tests.
