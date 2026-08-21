"""
Order lookup tool.

The model NEVER sees data/orders.json. It only ever receives the return
value of `lookup_order()`, and only when it actually calls the tool.

Sanitization follows data/orders-data-dictionary.md exactly:
- Only the listed customer-safe fields are ever returned.
- customer.name / customer.email / customer.shipping_address and everything
  under `internal` (risk scores, warehouse notes, support tags) are dropped
  before the payload is constructed -- not filtered afterward -- so there is
  no code path where they could leak.
- `status` is authoritative. When status is cancelled/returned, a stale
  `estimated_delivery` is nulled out at the tool layer (not left to the
  model's judgment) so the model cannot reference a stale date even if it
  wanted to.
- When status is `exception`, we set `requires_human_handoff = True`
  deterministically.
"""
from __future__ import annotations

import json
import re
import dataclasses
from pathlib import Path
from typing import Optional

from google.genai import types

from . import config

_ID_RE = re.compile(r"^ORD-?(\d+)$")

STALE_ETA_STATUSES = {"cancelled", "returned"}


@dataclasses.dataclass
class LookupResult:
    found: bool
    order_id: str
    data: Optional[dict] = None
    error: Optional[str] = None


def normalize_order_id(raw: str) -> str:
    """Normalize harmless formatting differences without guessing a
    different ID. Handles: surrounding whitespace, case, trailing
    punctuation, and a missing hyphen between ORD and the digits."""
    cleaned = raw.strip().strip(".,!?;:").upper()
    cleaned = re.sub(r"\s+", "", cleaned)
    m = _ID_RE.match(cleaned)
    if m:
        return f"ORD-{m.group(1)}"
    return cleaned


class OrdersTool:
    def __init__(self, orders_path: Path = config.ORDERS_PATH):
        raw = json.loads(orders_path.read_text(encoding="utf-8"))
        self.snapshot_at = raw["dataset_name"], raw["snapshot_at"]
        self._by_id = {o["order_id"]: o for o in raw["orders"]}

    def lookup_order(self, order_id_raw: str) -> LookupResult:
        if not order_id_raw or not order_id_raw.strip():
            return LookupResult(found=False, order_id=order_id_raw or "",
                                 error="missing_order_id")

        normalized = normalize_order_id(order_id_raw)

        if not re.match(r"^ORD-\d+$", normalized):
            return LookupResult(found=False, order_id=normalized,
                                 error="malformed_order_id")

        order = self._by_id.get(normalized)
        if order is None:
            return LookupResult(found=False, order_id=normalized,
                                 error="not_found")

        return LookupResult(found=True, order_id=normalized,
                             data=self._sanitize(order))

    @staticmethod
    def _sanitize(order: dict) -> dict:
        status = order["status"]
        eta = order.get("estimated_delivery")
        if status in STALE_ETA_STATUSES:
            eta = None  # deterministically drop stale ETA, never model's call

        safe = {
            "order_id": order["order_id"],
            "membership_tier": order.get("membership_tier"),
            "items": [
                {"name": i["name"], "quantity": i["quantity"], "final_sale": i["final_sale"]}
                for i in order.get("items", [])
            ],
            "placed_at": order.get("placed_at"),
            "status": status,
            "status_updated_at": order.get("status_updated_at"),
            "shipped_at": order.get("shipped_at"),
            "delivered_at": order.get("delivered_at"),
            "carrier": order.get("carrier"),
            "tracking_number": order.get("tracking_number"),
            "estimated_delivery": eta,
            "customer_safe_message": order.get("customer_safe_message"),
            "requires_human_handoff": status == "exception",
        }
        # Explicit assertion, not just omission: internal/customer keys are
        # never read past this point. (Defensive; also covered by tests.)
        assert "internal" not in safe and "customer" not in safe
        return safe


ORDER_LOOKUP_TOOL_DECLARATION = types.FunctionDeclaration(
    name="order_lookup",
    description=(
        "Look up the current status of a customer order by order ID. "
        "Returns only customer-safe fields. Call this whenever the customer "
        "asks about the status, location, or arrival of a specific order and "
        "an order ID is available. Do not call this without an order ID -- "
        "ask the customer for one instead."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "order_id": types.Schema(
                type=types.Type.STRING,
                description="The order ID as given by the customer, e.g. 'ORD-1007'.",
            )
        },
        required=["order_id"],
    ),
)

ORDER_LOOKUP_TOOL_SCHEMA = {
    "name": "order_lookup",
    "description": (
        "Look up the current status of a customer order by order ID. "
        "Returns only customer-safe fields. Call this whenever the customer "
        "asks about the status, location, or arrival of a specific order and "
        "an order ID is available. Do not call this without an order ID -- "
        "ask the customer for one instead."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The order ID as given by the customer, e.g. 'ORD-1007'.",
            }
        },
        "required": ["order_id"],
    },
}
