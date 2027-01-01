"""Unit tests for the chat agent's deterministic half.

The model's choices -- which filters to set, how it words a heads-up -- belong
in an eval suite. What is tested here is what must hold whatever the model does:
which notes may reach a renter, that an unknown hard field is labelled rather
than dropped, and that a bad tool call comes back as an error the model can read
instead of an exception. Nothing in this file makes a network call.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from havn import agent
from havn.cards import brief, card, ensure_cards, fee_notes, markers_alone, title
from havn.tools import SearchArgs, ToolError, _card, footage_concerns, other_types_note, parse_ref, ref_of
from havn.vocab import PROPERTY_TYPES, matching_types, property_type_guide


def prop(**overrides) -> SimpleNamespace:
    """A stand-in Property row with only the fields a test cares about."""
    fields = dict(
        id=uuid.UUID("c2a68170-0000-0000-0000-000000000000"), code=14,
        property_type="flat", bedrooms=1, area="Jahi", location_raw=None, places=["Banana Island"],
        rent=4_000_000, total_move_in_cost=5_115_000, eligibility_notes=None,
        media_tags=None, confidence_notes=None,
        caution_fee=400_000, agency_legal_pct=15, inspection_fee=15_000,
        other_fees=None, other_fees_note=None, other_fees_recurring=False,
        video_urls=["https://example.com/v.mp4"], photo_urls=None,
    )
    return SimpleNamespace(**{**fields, **overrides})


def concern(certainty: str, issue: str = "damp") -> dict:
    return {"issue": issue, "evidence": "stain on ceiling", "source": "video 1 @ 00:10", "certainty": certainty}


class TestFootageConcerns:
    def test_only_clear_defects_are_given(self):
        media = {
            "rooms": [{"concerns": [concern("clear", "cracked tiles"), concern("possible", "damp")]}],
            "unit_concerns": [concern("possible", "drainage")],
        }
        notes = footage_concerns(prop(media_tags=media))
        assert len(notes) == 1 and "cracked tiles" in notes[0]

    def test_agent_says_new_but_footage_shows_wear(self):
        media = {"agent_claims_new": True, "newness": "previously_occupied", "newness_evidence": "scuffed walls"}
        assert any("scuffed walls" in note for note in footage_concerns(prop(media_tags=media)))


class TestCards:
    def test_title_carries_size_type_place_and_district(self):
        assert title(prop()) == "One-bedroom flat at Banana Island, Jahi"
        assert title(prop(property_type="self_contain", places=None)) == "Self-contain in Jahi"
        assert title(prop(property_type=None, bedrooms=None, places=None)) == "Home in Jahi"

    def test_card_order_and_fee_breakdown(self):
        media = {"summary": "Bright room.", "rooms": [{"concerns": [concern("clear", "cracked tiles")]}]}
        text = card(prop(media_tags=media))
        assert text.startswith("**H14 · One-bedroom flat at Banana Island, Jahi**")
        assert "Agency & legal (15% of rent) ₦600,000" in text
        assert text.index("₦5,115,000") < text.index("<video") < text.index("Bright room.")
        assert "cracked tiles" not in text  # defects only when the renter asks

    def test_card_says_what_the_listing_does_not(self):
        assert "**Not stated in the listing:** bedrooms, rent" in card(prop(bedrooms=None, rent=None))

    def test_a_home_the_reply_left_out_still_gets_a_card(self):
        assert ensure_cards("Two homes:\n[[H14]]", ["H14", "H3"]) == "Two homes:\n[[H14]]\n\n[[H3]]"
        assert ensure_cards("[[h14]] and [[H3]]", ["H14", "H3"]) == "[[h14]] and [[H3]]"

    def test_added_cards_go_before_the_closing_line(self):
        reply = "Here:\n\n[[H14]]\n\nWant the area notes?"
        assert ensure_cards(reply, ["H14", "H3"]) == "Here:\n\n[[H14]]\n\n[[H3]]\n\nWant the area notes?"
        assert ensure_cards("No cards placed.\n", ["H3"]) == "No cards placed.\n\n[[H3]]\n"

    def test_brief_is_one_line_with_title_and_figures_and_no_marker(self):
        # No marker: the brief must not read as a format the model should write.
        assert brief(prop()) == "H14 · One-bedroom flat at Banana Island, Jahi · rent ₦4,000,000 · move-in ₦5,115,000"

    def test_text_after_a_marker_on_its_line_is_dropped(self):
        copied = "Here:\n[[H14]] One-bedroom flat at Aleita, Lugbe · rent ₦1,800,000\nWant more?"
        assert markers_alone(copied) == "Here:\n[[H14]]\nWant more?"
        assert ensure_cards(copied, ["H14"]) == "Here:\n[[H14]]\nWant more?"


class TestFeeNotes:
    def test_review_only_notes_stay_internal(self):
        confidence = {
            "edited_by_hand": ["rent: 3m -> 4m"],
            "footage_concerns": ["[possible] damp: stain (video 1)"],
            "source_conflicts": ["Listing claims 2 bedroom(s); only 1 could be distinguished"],
            "geocoding": "Nominatim matched the district only",
            "fee_exclusions": ["Service charge of 500,000 is recurring and is excluded."],
            "stated_total_check": "Agent states a total of 5,600,000.",
        }
        assert fee_notes(prop(confidence_notes=confidence)) == [
            "Service charge of 500,000 is recurring and is excluded.",
            "Agent states a total of 5,600,000.",
        ]


class TestSearchCards:
    def test_unknown_hard_field_is_labelled_not_dropped(self):
        card = _card(prop(bedrooms=None, rent=None), SearchArgs(min_bedrooms=2, max_rent=3_000_000))
        assert card["not_stated"] == ["bedrooms", "rent"]

    def test_empty_typed_search_names_the_types_that_would_match(self):
        note = other_types_note({"flat": 4, "self_contain": 1})
        assert note["other_types_matching"] == {"flat": 4, "self contain": 1}

    def test_unknown_field_not_filtered_on_is_not_flagged(self):
        assert "not_stated" not in _card(prop(bedrooms=None), SearchArgs(areas=["Jahi"]))


class TestRefs:
    def test_ref_round_trips(self):
        assert ref_of(prop()) == "H14"

    @pytest.mark.parametrize("typed", ["H14", "h14", "#H14", " 14 "])
    def test_accepts_what_a_renter_types(self, typed):
        assert parse_ref(typed) == 14

    @pytest.mark.parametrize("bad", ["", "H", "#c2a681", "H14a", "HV-014"])
    def test_rejects_non_refs(self, bad):
        with pytest.raises(ToolError):
            parse_ref(bad)


class TestExecuteToolCall:
    @pytest.fixture(autouse=True)
    def no_logging(self, monkeypatch):
        monkeypatch.setattr(agent, "_log", lambda *args, **kwargs: None)

    def error(self, name: str, arguments: str) -> str:
        return json.loads(agent.execute_tool_call(name, arguments, session_id="test"))["error"]

    def test_unknown_tool(self):
        assert "no tool" in self.error("book_viewing", "{}")

    def test_malformed_json(self):
        assert "not valid JSON" in self.error("search_properties", "{areas:")

    def test_area_outside_the_vocabulary(self):
        assert "Invalid arguments" in self.error("search_properties", '{"areas": ["Wuse 2"]}')

    def test_bad_ref(self):
        assert "not a property ref" in self.error("get_property_details", '{"ref": "the second one"}')


class TestRunAgent:
    @pytest.fixture(autouse=True)
    def logged_calls(self):
        self.calls = []

    @pytest.fixture
    def saved(self, monkeypatch):
        turns = []
        monkeypatch.setattr(agent, "_save_turn", lambda *turn: turns.append(turn))
        monkeypatch.setattr(agent, "_log_model_call", lambda session_id, latency_ms, **logged: self.calls.append(logged))
        monkeypatch.setattr(agent, "load_history", lambda session_id: [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "before"},
        ])
        return turns

    def client_answering(self, monkeypatch, content, sent=None):
        def create(**kwargs):
            if sent is not None:
                sent.extend(kwargs["messages"])
            if isinstance(content, Exception):
                raise content
            message = SimpleNamespace(tool_calls=None, content=content)
            usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        monkeypatch.setattr(agent, "get_client", lambda: client)

    def test_replays_stored_history_then_saves_the_turn(self, monkeypatch, saved):
        sent = []
        self.client_answering(monkeypatch, "here you go", sent)
        assert agent.run_agent("s1", "new message") == "here you go"
        assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
        assert sent[-1]["content"] == "new message"
        assert saved == [("s1", "new message", "here you go", None)]  # tracing is off in tests: no trace id

    def test_failed_model_call_saves_nothing(self, monkeypatch, saved):
        self.client_answering(monkeypatch, RuntimeError("rate limited"))
        with pytest.raises(RuntimeError):
            agent.run_agent("s1", "new message")
        assert saved == []

    def test_a_successful_call_logs_its_tokens(self, monkeypatch, saved):
        self.client_answering(monkeypatch, "here you go")
        agent.run_agent("s1", "new message")
        assert self.calls[0]["usage"].prompt_tokens == 100
        assert "error" not in self.calls[0]

    def test_cached_tokens_are_read_from_the_usage_details(self):
        details = SimpleNamespace(cached_tokens=1280)
        assert agent._cached_tokens(SimpleNamespace(prompt_tokens_details=details)) == 1280

    def test_no_details_means_nothing_was_cached_and_no_usage_means_unknown(self):
        assert agent._cached_tokens(SimpleNamespace(prompt_tokens_details=None)) == 0
        assert agent._cached_tokens(None) is None

    def test_a_failed_call_is_logged_with_its_error(self, monkeypatch, saved):
        self.client_answering(monkeypatch, RuntimeError("rate limited"))
        with pytest.raises(RuntimeError):
            agent.run_agent("s1", "new message")
        assert "rate limited" in self.calls[0]["error"]

    def test_log_writes_go_to_the_background_writer(self, monkeypatch):
        queued = []
        monkeypatch.setattr(agent._log_writer, "submit", lambda write, row: queued.append(row))
        agent._log("s1", "search_properties", {}, {}, 12)
        assert isinstance(queued[0], agent.ToolCallLog) and queued[0].latency_ms == 12

    def test_a_failed_log_write_is_swallowed(self, monkeypatch):
        def broken():
            raise RuntimeError("database away")
        monkeypatch.setattr(agent, "session_scope", broken)
        agent._write_log(agent.ToolCallLog(session_id="s1"))  # no exception

    def test_empty_answer_becomes_the_stuck_reply(self, monkeypatch, saved):
        self.client_answering(monkeypatch, None)
        assert agent.run_agent("s1", "new message") == agent.STUCK_REPLY


class TestPropertyTypes:
    def test_self_contain_search_also_finds_bqs_but_not_the_reverse(self):
        assert matching_types(["self_contain"]) == ["self_contain", "boys_quarters"]
        assert matching_types(["boys_quarters"]) == ["boys_quarters"]

    def test_expansion_does_not_duplicate_a_type_already_asked_for(self):
        assert matching_types(["self_contain", "boys_quarters"]) == ["self_contain", "boys_quarters"]

    def test_a_bq_is_named_as_one_in_its_title(self):
        # A self-contain search also finds BQs; the title is where the renter sees which.
        assert title(prop(property_type="boys_quarters", places=None)) == "Boys' quarters (BQ) in Jahi"

    def test_every_type_is_in_the_guide_given_to_the_model(self):
        guide = property_type_guide()
        assert all(f"- {kind}:" in guide for kind in PROPERTY_TYPES)


class TestCost:
    def test_each_token_kind_is_priced_separately(self):
        cost = agent._cost_details({"input": 1_000_000, "input_cached": 2_000_000, "output": 500_000})
        assert cost == pytest.approx({"input": 0.15, "input_cached": 0.15, "output": 0.30, "total": 0.60})
