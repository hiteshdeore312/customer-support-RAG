import json
from src.agent import serialize_tool_result


def test_tool_result_is_valid_json_not_python_repr():
    payload = {"found": True, "status": "shipped", "estimated_delivery": None,
               "requires_human_handoff": False}
    serialized = serialize_tool_result(payload)
    # Must round-trip through json.loads (a Python repr like
    # "{'found': True, ...}" would raise here).
    round_tripped = json.loads(serialized)
    assert round_tripped == payload
    # And must use JSON literals, not Python literals.
    assert "None" not in serialized
    assert "True" not in serialized
    assert "null" in serialized
    assert "true" in serialized
