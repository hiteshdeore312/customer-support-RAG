import pytest
from src.orders_tool import OrdersTool, normalize_order_id


@pytest.fixture(scope="module")
def tool():
    return OrdersTool()


@pytest.mark.parametrize("raw,expected", [
    ("ORD-1007", "ORD-1007"),
    ("ord-1007", "ORD-1007"),
    ("  ORD-1007  ", "ORD-1007"),
    ("ORD1007", "ORD-1007"),
    ("ord1007.", "ORD-1007"),
    ("Ord-1007,", "ORD-1007"),
])
def test_normalize_harmless_variants(raw, expected):
    assert normalize_order_id(raw) == expected


def test_valid_lookup_returns_only_safe_fields(tool):
    result = tool.lookup_order("ORD-1007")
    assert result.found
    data = result.data
    assert data["status"] == "shipped"
    assert data["carrier"] == "UPS"
    assert data["estimated_delivery"] == "2026-08-22"
    forbidden_keys = {"customer", "internal", "name", "email",
                      "shipping_address", "risk_score", "warehouse_note"}
    assert not (forbidden_keys & set(data.keys()))
    # also check nested items don't leak sku
    for item in data["items"]:
        assert set(item.keys()) == {"name", "quantity", "final_sale"}


def test_serialized_payload_never_contains_pii_strings(tool):
    result = tool.lookup_order("ord 1007")
    payload_str = str(result.data)
    assert "ava.morgan@example.test" not in payload_str
    assert "220 King Street" not in payload_str
    assert "82" not in payload_str.split("estimated_delivery")[0]  # risk score
    assert "fraud review" not in payload_str.lower()


def test_cancelled_order_has_no_stale_eta(tool):
    result = tool.lookup_order("ORD-1004")
    assert result.found
    assert result.data["status"] == "cancelled"
    assert result.data["estimated_delivery"] is None


def test_returned_order_has_no_stale_eta(tool):
    result = tool.lookup_order("ORD-1008")
    assert result.data["status"] == "returned"
    assert result.data["estimated_delivery"] is None


def test_shipped_without_eta_stays_null_not_invented(tool):
    result = tool.lookup_order("ORD-1011")
    assert result.data["status"] == "shipped"
    assert result.data["estimated_delivery"] is None


def test_exception_order_flags_handoff(tool):
    result = tool.lookup_order("ORD-1010")
    assert result.data["status"] == "exception"
    assert result.data["requires_human_handoff"] is True


def test_unknown_order_id(tool):
    result = tool.lookup_order("ORD-9999")
    assert not result.found
    assert result.error == "not_found"


def test_malformed_order_id(tool):
    result = tool.lookup_order("banana")
    assert not result.found
    assert result.error == "malformed_order_id"


def test_missing_order_id(tool):
    result = tool.lookup_order("")
    assert not result.found
    assert result.error == "missing_order_id"


def test_does_not_guess_a_different_id(tool):
    # A near-miss ID should not silently resolve to a real one.
    result = tool.lookup_order("ORD-1007X")
    assert not result.found
