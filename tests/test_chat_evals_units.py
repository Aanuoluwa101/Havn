"""The chat eval harness's code checks (evals/chat.py), on made-up turns. No model or network calls."""
from __future__ import annotations

from evals.chat import _resolve, code_checks


def turn(reply="", shown=(), tools=()):
    return {"user": "u", "reply": reply, "shown": list(shown), "tools": list(tools)}


def search(**arguments):
    return {"name": "search_properties", "arguments": arguments, "result": {}}


def score(expects, turns):
    return code_checks(output={"turns": turns}, expected_output={"turns": expects})


def test_placeholders_become_what_a_turn_showed():
    turns = [turn(shown=["H3", "H5"])]
    assert _resolve({"must_include": ["$shown_turn_1", "H9"]}, turns) == {"must_include": ["H3", "H5", "H9"]}
    assert _resolve("$shown_turn_1[2]", turns) == "H5"
    assert _resolve("$shown_turn_1[3]", turns) is None


def test_a_search_passes_when_any_call_matches_and_null_means_unset():
    expect = {"search": {"areas": ["Dawaki"], "min_bedrooms": None, "property_types": []}}
    calls = [search(areas=["Dawaki"], min_bedrooms=1), search(areas=["Dawaki"])]
    assert score([expect], [turn(tools=calls)])["value"] == 1


def test_a_carried_over_filter_fails_and_says_which():
    result = score([{"search": {"areas": ["Dawaki"], "min_bedrooms": None}}],
                   [turn(tools=[search(areas=["Dawaki"], min_bedrooms=1)])])
    assert result["value"] == 0 and "min_bedrooms=1" in result["comment"]


def test_refs_compare_however_the_model_typed_them():
    assert score([{"search": {"like_ref": "H14"}}], [turn(tools=[search(like_ref="h14")])])["value"] == 1


def test_reply_words_ignore_cards_and_case():
    expect = {"reply": {"must_not_mention": ["nearby"]}, "shown": {"must_include": ["H17"]}}
    assert score([expect], [turn("Here:\n[[H17]]", shown=["H17"])])["value"] == 1
    assert score([expect], [turn("Try a Nearby district", shown=["H17"])])["value"] == 0.5


def test_a_turn_not_reached_fails_its_checks():
    result = score([{}, {"tools": {"must_include": ["search_properties"]}}],
                   [{"user": "u", "error": "RateLimitError()", "tools": []}])
    assert result["value"] == 0 and "not reached" in result["comment"]
