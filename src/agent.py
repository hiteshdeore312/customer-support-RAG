from __future__ import annotations

import dataclasses
import json
from typing import Optional

from google import genai
from google.genai import types

from . import config
from .kb import KnowledgeBase, format_context_block
from .orders_tool import OrdersTool, ORDER_LOOKUP_TOOL_DECLARATION
from .prompt import build_system_prompt
from .response_parser import parse_response, ParsedResponse
from .tracing import Tracer


def serialize_tool_result(payload: dict) -> str:
    """Serialize a tool result for the model. Must be standard JSON (null/
    true/false), not a Python repr (None/True/False) -- see bug diary #3."""
    return json.dumps(payload)


@dataclasses.dataclass
class TurnResult:
    parsed: ParsedResponse
    tool_calls: list[dict]
    retrieved: list[str]


class Session:
    """Holds the message history for one conversation. Sessions are fully
    independent -- nothing is shared across Session instances, so one
    customer's conversation can never bleed into another's."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.messages: list[types.Content] = []
        # Rolling window of recent user turns, used only to build a better
        # retrieval query for follow-ups like "what about Canada?". This is
        # a query-expansion heuristic, not full coreference resolution --
        # see README limitations.
        self._recent_user_turns: list[str] = []


class Agent:
    def __init__(self, kb: Optional[KnowledgeBase] = None,
                 orders_tool: Optional[OrdersTool] = None,
                 tracer: Optional[Tracer] = None,
                 client: Optional[genai.Client] = None):
        self.kb = kb or KnowledgeBase()
        self.orders_tool = orders_tool or OrdersTool()
        self.tracer = tracer or Tracer()
        self.system_prompt = build_system_prompt()
        self.client = client or genai.Client(api_key=config.GEMINI_API_KEY)

    def _retrieval_query(self, session: Session, user_message: str) -> str:
        window = session._recent_user_turns[-1:] + [user_message]
        return " ".join(window)

    def handle_turn(self, session: Session, user_message: str) -> TurnResult:
        self.tracer.log("user_message", session_id=session.session_id,
                         text=user_message)

        query = self._retrieval_query(session, user_message)
        results = self.kb.search(query)
        conflicts = self.kb.detect_conflicts([c for c, _ in results])
        context_block = format_context_block(results, conflicts)
        retrieved_names = [c.citation for c, _ in results]

        self.tracer.log("retrieval", session_id=session.session_id, query=query,
                         retrieved=[{"source": c.citation,
                                     "score": round(float(s), 3),
                                     "authoritative": c.is_authoritative}
                                    for c, s in results],
                         conflicts=conflicts)

        session._recent_user_turns.append(user_message)
        session.messages.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=f"{context_block}\n\n<customer_message>\n{user_message}\n</customer_message>"
                    )
                ],
            )
        )

        tool_calls_made = []
        final_text = ""

        generate_config = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            tools=[types.Tool(function_declarations=[ORDER_LOOKUP_TOOL_DECLARATION])],
            temperature=0.0,
        )

        for _ in range(config.MAX_TOOL_ITERATIONS):
            response = self.client.models.generate_content(
                model=config.MODEL_NAME,
                contents=session.messages,
                config=generate_config,
            )

            candidate = response.candidates[0] if response.candidates else None
            if candidate is None or candidate.content is None:
                final_text = (
                    "I'm having trouble completing that lookup right now. "
                    "[[META]]\nsources: \nhandoff: true\nhandoff_reason: empty model response\n[[/META]]"
                )
                break

            session.messages.append(candidate.content)

            function_calls = (
                [p.function_call for p in candidate.content.parts if p.function_call is not None]
                if candidate.content.parts else []
            )
            text_parts = (
                [p.text for p in candidate.content.parts if p.text is not None]
                if candidate.content.parts else []
            )

            if not function_calls:
                final_text = response.text or "\n".join(text_parts)
                break

            tool_response_parts = []
            for fc in function_calls:
                fc_args = fc.args if isinstance(fc.args, dict) else (
                    fc.args.model_dump() if hasattr(fc.args, "model_dump") else {}
                )
                order_id_raw = fc_args.get("order_id", "")
                result = self.orders_tool.lookup_order(order_id_raw)
                sanitized_payload = (
                    {"found": True, **result.data} if result.found
                    else {"found": False, "error": result.error, "order_id": result.order_id}
                )
                tool_calls_made.append({
                    "name": fc.name,
                    "input": fc_args,
                    "output": sanitized_payload,
                })
                self.tracer.log("tool_call", session_id=session.session_id,
                                 name=fc.name, input=fc_args, output=sanitized_payload)
                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=fc.name,
                        response={"result": sanitized_payload}
                    )
                )
            session.messages.append(types.Content(role="user", parts=tool_response_parts))
        else:
            final_text = "\n".join(text_parts) if text_parts else (
                "I'm having trouble completing that lookup right now. "
                "[[META]]\nsources: \nhandoff: true\nhandoff_reason: tool loop exceeded\n[[/META]]"
            )

        parsed = parse_response(final_text)
        self.tracer.log("final_response", session_id=session.session_id,
                         answer=parsed.answer, sources=parsed.sources,
                         handoff=parsed.handoff, handoff_reason=parsed.handoff_reason)

        return TurnResult(parsed=parsed, tool_calls=tool_calls_made, retrieved=retrieved_names)
