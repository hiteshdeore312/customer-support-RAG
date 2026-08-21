from src.response_parser import parse_response


def test_parses_sources_and_handoff():
    text = (
        "Your return window is 30 calendar days from delivery.\n"
        "[[META]]\n"
        "sources: 01-returns-policy-current.md\n"
        "handoff: false\n"
        "handoff_reason: none\n"
        "[[/META]]"
    )
    r = parse_response(text)
    assert r.answer == "Your return window is 30 calendar days from delivery."
    assert r.sources == ["01-returns-policy-current.md"]
    assert r.handoff is False


def test_multiple_sources_parsed():
    text = (
        "Answer text.\n[[META]]\nsources: 03-final-sale-and-promotions.md, "
        "04-damaged-or-wrong-items.md\nhandoff: true\nhandoff_reason: needs review\n[[/META]]"
    )
    r = parse_response(text)
    assert r.sources == ["03-final-sale-and-promotions.md", "04-damaged-or-wrong-items.md"]
    assert r.handoff is True
    assert r.handoff_reason == "needs review"


def test_missing_meta_block_fails_closed_to_handoff_true():
    # Regression test for bug diary #2: a malformed/missing meta block
    # must never silently look like "no handoff needed".
    r = parse_response("Sorry, something went wrong.")
    assert r.handoff is True
    assert "format error" in r.handoff_reason
    assert r.sources == []


def test_answer_text_excludes_meta_block():
    text = "Plain answer.\n[[META]]\nsources: \nhandoff: false\nhandoff_reason: none\n[[/META]]"
    r = parse_response(text)
    assert "[[META]]" not in r.answer
    assert r.answer == "Plain answer."
