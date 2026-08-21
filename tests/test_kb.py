import pytest
from src.kb import KnowledgeBase


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


def test_indexes_all_active_docs(kb):
    filenames = {c.filename for c in kb.chunks}
    assert "01-returns-policy-current.md" in filenames
    assert "14-internal-content-migration-notes.md" in filenames  # still indexed


def test_active_doc_is_authoritative(kb):
    chunks = [c for c in kb.chunks if c.filename == "01-returns-policy-current.md"]
    assert all(c.is_authoritative for c in chunks)


def test_superseded_doc_is_not_authoritative(kb):
    chunks = [c for c in kb.chunks if c.filename == "02-returns-policy-legacy.md"]
    assert chunks and all(not c.is_authoritative for c in chunks)


def test_draft_internal_doc_is_not_authoritative(kb):
    chunks = [c for c in kb.chunks if c.filename == "14-internal-content-migration-notes.md"]
    assert chunks and all(not c.is_authoritative for c in chunks)


def test_return_window_query_surfaces_current_policy(kb):
    results = kb.search("how many days to return a backpack")
    top_files = [c.filename for c, _ in results]
    assert "01-returns-policy-current.md" in top_files


def test_breeze_tumbler_conflict_detected(kb):
    results = kb.search("can I put the breeze tumbler in the dishwasher")
    chunks = [c for c, _ in results]
    conflicts = kb.detect_conflicts(chunks)
    assert any(
        set(c["docs"]) == {"11-product-care.md", "12-breeze-tumbler-product-card.md"}
        for c in conflicts
    )


def test_stemming_matches_ship_to_shipping_and_ships(kb):
    # Regression test for bug diary #1: without stemming, a query using
    # "ship" scored zero overlap against corpus text using "ships"/
    # "shipping", and the international-shipping doc could rank below
    # clearly irrelevant documents for any out-of-vocabulary country name.
    for country in ["Germany", "France", "Japan", "Brazil"]:
        results = kb.search(f"Can you ship an Atlas Weekender to {country}?", top_k=3)
        top_files = [c.filename for c, _ in results]
        assert "06-international-shipping.md" in top_files, (
            f"international shipping doc missing from top-3 for country={country}"
        )
        # It should also be a clear top score, not a marginal last-place fit.
        assert results[0][0].filename == "06-international-shipping.md"


def test_no_conflict_flagged_when_only_one_side_retrieved(kb):
    # Simulate a result set containing only one side of the known conflict.
    only_one_side = [c for c in kb.chunks if c.filename == "12-breeze-tumbler-product-card.md"]
    conflicts = kb.detect_conflicts(only_one_side)
    assert conflicts == []
