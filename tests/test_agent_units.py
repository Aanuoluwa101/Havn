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
from havn.tools import SearchArgs, ToolError, _card, parse_ref, ref_of, renter_notes
from havn.vocab import PROPERTY_TYPES, matching_types, property_type_guide


def prop(**overrides) -> SimpleNamespace:
    """A stand-in Property row with only the fields a test cares about."""
    fields = dict(
        id=uuid.UUID("c2a68170-0000-0000-0000-000000000000"),
        property_type="flat", bedrooms=1, area="Jahi", location_raw=None,
        rent=4_000_000, total_move_in_cost=5_115_000, eligibility_notes=None,
        media_tags=None, confidence_notes=None,
    )
    return SimpleNamespace(**{**fields, **overrides})


def concern(certainty: str, issue: str = "damp") -> dict:
    return {"issue": issue, "evidence": "stain on ceiling", "source": "video 1 @ 00:10", "certainty": certainty}


class TestRenterNotes:
    def test_only_clear_defects_reach_the_renter(self):
        media = {
            "rooms": [{"concerns": [concern("clear", "cracked tiles"), concern("possible", "damp")]}],
            "unit_concerns": [concern("possible", "drainage")],
        }
        notes = renter_notes(prop(media_tags=media))
        assert len(notes) == 1 and "cracked tiles" in notes[0]

    def test_agent_says_new_but_footage_shows_wear(self):
        media = {"agent_claims_new": True, "newness": "previously_occupied", "newness_evidence": "scuffed walls"}
        assert any("scuffed walls" in note for note in renter_notes(prop(media_tags=media)))

    def test_review_only_notes_stay_internal(self):
        confidence = {
            "edited_by_hand": ["rent: 3m -> 4m"],
            "footage_concerns": ["[possible] damp: stain (video 1)"],
            "source_conflicts": ["Listing claims 2 bedroom(s); only 1 could be distinguished"],
            "geocoding": "Nominatim matched the district only",
            "fee_exclusions": ["Service charge of 500,000 is recurring and is excluded."],
            "stated_total_check": "Agent states a total of 5,600,000.",
        }
        assert renter_notes(prop(confidence_notes=confidence)) == [
            "Service charge of 500,000 is recurring and is excluded.",
            "Agent states a total of 5,600,000.",
        ]


class TestSearchCards:
    def test_unknown_hard_field_is_labelled_not_dropped(self):
        card = _card(prop(bedrooms=None, rent=None), SearchArgs(min_bedrooms=2, max_rent=3_000_000))
        assert card["not_stated"] == ["bedrooms", "rent"]

    def test_unknown_field_not_filtered_on_is_not_flagged(self):
        assert "not_stated" not in _card(prop(bedrooms=None), SearchArgs(areas=["Jahi"]))


class TestRefs:
    def test_ref_round_trips(self):
        assert ref_of(prop()) == "#c2a681"
        assert parse_ref("#C2A681") == "c2a681"

    @pytest.mark.parametrize("bad", ["", "#xyz123", "c2a6", "c2a68170-0000"])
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
        assert saved == [("s1", "new message", "here you go")]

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

    def test_empty_answer_becomes_the_stuck_reply(self, monkeypatch, saved):
        self.client_answering(monkeypatch, None)
        assert agent.run_agent("s1", "new message") == agent.STUCK_REPLY


class TestPropertyTypes:
    def test_self_contain_search_also_finds_bqs_but_not_the_reverse(self):
        assert matching_types(["self_contain"]) == ["self_contain", "boys_quarters"]
        assert matching_types(["boys_quarters"]) == ["boys_quarters"]

    def test_expansion_does_not_duplicate_a_type_already_asked_for(self):
        assert matching_types(["self_contain", "boys_quarters"]) == ["self_contain", "boys_quarters"]

    def test_a_bq_always_carries_the_facilities_warning(self):
        assert any("own toilet and bathroom" in note for note in renter_notes(prop(property_type="boys_quarters")))
        assert renter_notes(prop(property_type="self_contain")) == []

    def test_every_type_is_in_the_guide_given_to_the_model(self):
        guide = property_type_guide()
        assert all(f"- {kind}:" in guide for kind in PROPERTY_TYPES)
