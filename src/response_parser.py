import re
import dataclasses

_META_RE = re.compile(r"\[\[META\]\](.*?)\[\[/META\]\]", re.DOTALL)


@dataclasses.dataclass
class ParsedResponse:
    answer: str
    sources: list[str]
    handoff: bool
    handoff_reason: str
    raw: str


def parse_response(text: str) -> ParsedResponse:
    m = _META_RE.search(text)
    answer = text[: m.start()].strip() if m else text.strip()
    sources: list[str] = []
    # BUG (README bug diary #2): this used to default to handoff=False when
    # the [[META]] block was missing or malformed (e.g. the model forgot the
    # format, or truncated on a token limit). That silently suppressed a
    # safety-critical signal -- a formatting slip would look identical to
    # "no handoff needed". Failing OPEN on a missing meta block is wrong for
    # a signal whose false-negative cost (customer proceeds without a
    # recommended human handoff) is worse than its false-positive cost
    # (customer sees an unnecessary handoff note). So: fail closed instead.
    handoff = not bool(m)
    handoff_reason = "none" if m else "response format error: no [[META]] block found"
    if m:
        block = m.group(1)
        for line in block.strip().splitlines():
            line = line.strip()
            if line.lower().startswith("sources:"):
                val = line.split(":", 1)[1].strip()
                sources = [s.strip() for s in val.split(",") if s.strip()]
            elif line.lower().startswith("handoff:"):
                handoff = line.split(":", 1)[1].strip().lower() == "true"
            elif line.lower().startswith("handoff_reason:"):
                handoff_reason = line.split(":", 1)[1].strip()
    return ParsedResponse(answer=answer, sources=sources, handoff=handoff,
                           handoff_reason=handoff_reason, raw=text)
