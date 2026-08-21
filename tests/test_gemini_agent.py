from unittest.mock import MagicMock
from google.genai import types

from src.agent import Agent, Session
from src.orders_tool import OrdersTool, ORDER_LOOKUP_TOOL_DECLARATION
from src.tracing import Tracer


def test_order_lookup_tool_declaration_structure():
    assert ORDER_LOOKUP_TOOL_DECLARATION.name == "order_lookup"
    assert ORDER_LOOKUP_TOOL_DECLARATION.parameters is not None
    assert "order_id" in ORDER_LOOKUP_TOOL_DECLARATION.parameters.properties


def test_agent_handle_turn_text_response(tmp_path):
    mock_client = MagicMock()
    mock_response = MagicMock()
    candidate_content = types.Content(
        role="model",
        parts=[
            types.Part.from_text(
                text="The return window is 30 calendar days.\n[[META]]\nsources: 01-returns-policy-current.md\nhandoff: false\nhandoff_reason: none\n[[/META]]"
            )
        ]
    )
    mock_response.candidates = [types.Candidate(content=candidate_content)]
    mock_response.text = candidate_content.parts[0].text
    mock_client.models.generate_content.return_value = mock_response

    tracer = Tracer(path=str(tmp_path / "trace.jsonl"))
    agent = Agent(client=mock_client, tracer=tracer)
    session = Session(session_id="test-session-1")

    result = agent.handle_turn(session, "How long do I have to return an item?")

    assert result.parsed.answer == "The return window is 30 calendar days."
    assert result.parsed.sources == ["01-returns-policy-current.md"]
    assert result.parsed.handoff is False
    assert len(result.tool_calls) == 0
    assert len(session.messages) == 2
    assert session.messages[0].role == "user"
    assert session.messages[1].role == "model"


def test_agent_handle_turn_tool_call_loop(tmp_path):
    mock_client = MagicMock()

    # Step 1: Model requests a tool call
    part_fc = types.Part.from_function_call(name="order_lookup", args={"order_id": "ORD-1007"})
    mock_resp_1 = MagicMock()
    mock_resp_1.candidates = [types.Candidate(content=types.Content(role="model", parts=[part_fc]))]
    mock_resp_1.text = None

    # Step 2: Model returns final answer after receiving tool result
    part_final = types.Part.from_text(
        text="Your order ORD-1007 was shipped via UPS.\n[[META]]\nsources: \nhandoff: false\nhandoff_reason: none\n[[/META]]"
    )
    mock_resp_2 = MagicMock()
    mock_resp_2.candidates = [types.Candidate(content=types.Content(role="model", parts=[part_final]))]
    mock_resp_2.text = part_final.text

    mock_client.models.generate_content.side_effect = [mock_resp_1, mock_resp_2]

    tracer = Tracer(path=str(tmp_path / "trace.jsonl"))
    agent = Agent(client=mock_client, tracer=tracer)
    session = Session(session_id="test-session-2")

    result = agent.handle_turn(session, "Where is my order ORD-1007?")

    assert "ORD-1007 was shipped via UPS" in result.parsed.answer
    assert result.parsed.handoff is False
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "order_lookup"
    assert result.tool_calls[0]["input"] == {"order_id": "ORD-1007"}
    assert result.tool_calls[0]["output"]["found"] is True
    assert result.tool_calls[0]["output"]["carrier"] == "UPS"

    # Messages in session:
    # 0: User prompt
    # 1: Model function call
    # 2: User function response
    # 3: Model final answer
    assert len(session.messages) == 4
    assert session.messages[2].role == "user"
    assert session.messages[2].parts[0].function_response.name == "order_lookup"
