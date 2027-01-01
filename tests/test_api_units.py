"""The web backend (havn/api.py) and the card data it sends. Agent, database and Langfuse are faked."""
from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from havn import api, cards
from havn.agent import Turn
from tests.test_agent_units import prop

SESSION = "web-" + "a" * 32


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "segments", lambda text: [{"type": "text", "text": text}])
    return TestClient(api.app)


def fake_db(monkeypatch, row):
    class Result:
        def scalars(self):
            return self

        def first(self):
            return row

    @contextmanager
    def scope():
        yield SimpleNamespace(execute=lambda statement: Result())

    monkeypatch.setattr(api, "session_scope", scope)


def events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


class TestSend:
    def test_reply_comes_back_with_its_id_and_can_be_rated(self, client, monkeypatch):
        monkeypatch.setattr(api, "chat_turn", lambda session_id, text, on_tool: Turn(f"you said {text}", 7, "trace-1"))
        response = client.post(f"/api/sessions/{SESSION}/messages", json={"text": " hi "})
        assert response.headers["content-type"].startswith("application/x-ndjson")
        assert events(response) == [{"type": "message", "message": {
            "id": 7, "role": "assistant", "segments": [{"type": "text", "text": "you said hi"}], "can_rate": True}}]

    def test_each_tool_is_announced_before_the_reply(self, client, monkeypatch):
        def turn(session_id, text, on_tool):
            on_tool("search_properties", '{"areas": ["Lugbe"]}')
            on_tool("get_property_details", '{"ref": "H14"}')
            return Turn("done", 7, "trace-1")
        monkeypatch.setattr(api, "chat_turn", turn)
        sent = events(client.post(f"/api/sessions/{SESSION}/messages", json={"text": "hi"}))
        assert [e.get("text") for e in sent[:2]] == ["Searching homes in Lugbe…", "Looking at H14…"]
        assert sent[2]["type"] == "message"

    def test_a_failed_turn_is_an_error_the_renter_can_retry(self, client, monkeypatch):
        def fail(session_id, text, on_tool):
            raise RuntimeError("rate limited")
        monkeypatch.setattr(api, "chat_turn", fail)
        sent = events(client.post(f"/api/sessions/{SESSION}/messages", json={"text": "hi"}))
        assert sent == [{"type": "error", "detail": api.FAILED_REPLY}]

    @pytest.mark.parametrize("session", ["web-123", "cli-" + "a" * 32, "eval-abc"])
    def test_only_web_session_ids_are_accepted(self, client, session):
        assert client.post(f"/api/sessions/{session}/messages", json={"text": "hi"}).status_code == 422

    def test_an_empty_message_is_refused(self, client):
        assert client.post(f"/api/sessions/{SESSION}/messages", json={"text": "   "}).status_code == 422


class TestFeedback:
    @pytest.fixture
    def scores(self, monkeypatch):
        sent = []
        monkeypatch.setattr(api, "get_langfuse", lambda: SimpleNamespace(create_score=lambda **kw: sent.append(kw)))
        return sent

    def url(self, message_id=7):
        return f"/api/sessions/{SESSION}/messages/{message_id}/feedback"

    def test_a_thumbs_down_with_a_comment_becomes_a_score_on_the_turns_trace(self, client, monkeypatch, scores):
        fake_db(monkeypatch, SimpleNamespace(trace_id="trace-1"))
        response = client.post(self.url(), json={"helpful": False, "comment": " showed a duplex "})
        assert response.status_code == 204
        assert scores == [{"name": "user_feedback", "value": 0, "data_type": "BOOLEAN", "trace_id": "trace-1",
                           "score_id": "feedback-7", "comment": "showed a duplex"}]

    def test_a_reply_not_in_this_chat_is_a_404(self, client, monkeypatch, scores):
        fake_db(monkeypatch, None)
        assert client.post(self.url(), json={"helpful": True}).status_code == 404 and scores == []

    def test_a_reply_saved_before_feedback_existed_is_a_409(self, client, monkeypatch, scores):
        fake_db(monkeypatch, SimpleNamespace(trace_id=None))
        assert client.post(self.url(), json={"helpful": True}).status_code == 409 and scores == []


class TestSegments:
    @pytest.fixture(autouse=True)
    def homes(self, monkeypatch):
        monkeypatch.setattr(cards, "_built", lambda text, build: {14: {"ref": "H14"}, 3: {"ref": "H3"}})

    def test_text_and_homes_in_order_and_a_repeat_or_unknown_home_is_plain_text(self):
        assert cards.segments("Two homes:\n[[H14]]\n[[H3]]\nAlso [[H14]] and [[H99]].") == [
            {"type": "text", "text": "Two homes:"},
            {"type": "home", "home": {"ref": "H14"}},
            {"type": "home", "home": {"ref": "H3"}},
            {"type": "text", "text": "Also H14 and H99."},
        ]


class TestCardData:
    def test_figures_come_from_the_row_and_photos_only_without_a_video(self):
        data = cards.card_data(prop())
        assert data["ref"] == "H14" and data["move_in_total"] == "₦5,115,000"
        assert {"label": "Agency & legal (15% of rent)", "amount": "₦600,000"} in data["move_in_parts"]
        assert data["photo_urls"] == []
        photos = cards.card_data(prop(video_urls=None, photo_urls=[f"p{i}" for i in range(6)]))
        assert photos["video_url"] is None and photos["photo_urls"] == ["p0", "p1", "p2", "p3"]


class TestStatus:
    @pytest.mark.parametrize("tool, arguments, said", [
        ("search_properties", '{"areas": ["Lugbe", "Kubwa"]}', "Searching homes in Lugbe and Kubwa…"),
        ("search_properties", "{}", "Searching homes…"),
        ("get_area_profile", '{"area": "Lugbe"}', "Reading my notes on Lugbe…"),
        ("search_properties", "{not json", "Searching homes…"),
        ("book_viewing", "{}", "Working on it…"),
    ])
    def test_what_the_renter_is_told(self, tool, arguments, said):
        assert api.status(tool, arguments) == said


def test_health_touches_the_database(client, monkeypatch):
    ran = []

    @contextmanager
    def scope():
        yield SimpleNamespace(execute=lambda statement: ran.append(str(statement)))

    monkeypatch.setattr(api, "session_scope", scope)
    assert client.get("/api/health").json() == {"ok": True}
    assert client.head("/api/health").status_code == 200
    assert ran == ["select 1", "select 1"]
