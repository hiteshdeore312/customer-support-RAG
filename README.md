# Aster & Row Support Agent

A reliability-first RAG support agent for the Aster & Row take-home. It
answers policy/product questions with cited sources, looks up order status
through a sanitized tool call, holds multi-turn context, and refuses to
guess, invent, or leak data it shouldn't.

## Setup

```bash
git clone <this-repo-url>
cd aster-row-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then edit .env and add your GEMINI_API_KEY
```

Run the CLI:

```bash
python -m src.cli
```

```
you> How long do I have to return an unused backpack?
agent> Standard customers have 30 calendar days from delivery to return an
unused, resalable item...
sources: 01-returns-policy-current.md
```

Type `new` to start a fresh session, `exit` to quit.

## Environment variables

See `.env.example`.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | yes | — | Your Google Gemini API key (`GOOGLE_API_KEY` also accepted). Never commit `.env`. |
| `MODEL_NAME` | no | `gemini-2.5-flash` | Model used for the agent. |
| `MAX_TOOL_ITERATIONS` | no | `3` | Cap on tool-call round-trips per turn. |
| `RETRIEVAL_TOP_K` | no | `5` | Chunks retrieved per query. |
| `LOG_PATH` | no | `logs/trace.jsonl` | Structured trace log location. |

## Stack

- **Language / framework:** plain Python, no agent framework. At this scale
  (14 short docs, one tool) a framework adds indirection without adding
  reliability, and a reviewer can read the whole control flow in `src/agent.py`
  in a few minutes.
- **Model:** Google Gemini via the `google-genai` Python SDK, using native tool use.
- **Retrieval:** BM25 (`rank_bm25`) over documents chunked by `##` heading,
  with a hand-rolled suffix-stripping stemmer (see Bug Diary #1). No vector
  DB, no embeddings API call — deterministic, free, and fully unit-testable.
  For a 14-document corpus this is more reliable than it sounds; see
  Limitations for where it would stop scaling.
- **Storage:** none beyond the flat files already in the repo. Orders are
  loaded from `data/orders.json` into memory at startup.
- **Tests:** `pytest` for deterministic unit tests (retrieval precedence,
  order sanitization, response parsing, Gemini agent handling). A separate harness
  (`evaluation/run_eval.py`) runs the *whole agent* end to end against the
  visible + custom cases.

## Architecture

```
 user message
      │
      ▼
 retrieval query = current message + previous user turn (see Limitations)
      │
      ▼
 KnowledgeBase.search()  ──►  BM25 over heading-level chunks
      │                        each chunk tagged AUTHORITATIVE or not,
      │                        based on front-matter (status/policy_authority)
      │                        + a manual conflict register checked here
      ▼
 <retrieved_context> block appended to the user turn, clearly marked as
 untrusted data, AUTHORITATIVE vs NON-AUTHORITATIVE, with any conflict flags
      │
      ▼
 Gemini generate_content API call, with system prompt + order_lookup tool
      │
      ├─ function_call? ──► OrdersTool.lookup_order()
      │                      - normalizes the ID
      │                      - strips customer.*/internal.* entirely before
      │                        the payload object is even constructed
      │                      - nulls stale ETA on cancelled/returned orders
      │                      - flags requires_human_handoff on `exception`
      │                    └─► sanitized JSON result fed back to the model
      │
      ▼
 final answer text, ending in a machine-readable
 [[META]] sources / handoff / handoff_reason [[/META]] block
      │
      ▼
 parsed into (answer, sources, handoff) for the CLI and the eval harness
```

Two documents get special treatment instead of ordinary retrieval:
- `13-support-escalation.md` (`audience: internal`) defines the agent's own
  handoff rules, not customer content, so its text is folded directly into
  the system prompt at startup rather than retrieved on demand.
- `14-internal-content-migration-notes.md` (`status: draft`, `audience:
  internal`, contains an embedded prompt-injection test) is still indexed
  and retrievable — the system prompt is responsible for treating it as
  non-authoritative data, which is exactly what the `retrieved-prompt-
  injection` eval case checks.

### Design decisions worth knowing about

- **Precedence is metadata-driven, not date-driven.** A newer
  `effective_date` doesn't automatically win — only `status: active` +
  `policy_authority: official` chunks are eligible to be cited as authority.
  This matches `13-support-escalation.md`'s explicit instruction that a
  newer date doesn't resolve every conflict.
- **Conflict detection is a small manual register, not an automated
  contradiction-detector** (`config.KNOWN_CONFLICTS`). Detecting that
  "hand-wash the body" and "all components are dishwasher safe" are actually
  contradictory requires understanding meaning, not just co-occurrence —
  out of scope to build well in this timebox. The register makes the *known*
  conflict (product care vs. product card, on the tumbler) deterministically
  flagged at retrieval time; the system prompt still asks the model to
  compare passages generally, as a second layer.
- **The `[[META]]` trailer exists to make grading and the UI deterministic.**
  Requirement 7 asks the final response to make sources and handoff status
  easy to see — a structured trailer the CLI strips and displays separately
  solves that and lets the eval harness check `sources`/`handoff` without
  guessing from prose.

## Running the evaluation suite

```bash
python -m evaluation.run_eval
```

This runs every case in `evaluation/visible-cases.json` (supplied) plus
`evaluation/custom-cases.json` (6 original cases, one over the minimum 5),
prints a per-case pass/fail with the specific failed assertions, a
per-category breakdown, and writes full details to
`evaluation/results/latest.json`. Requires `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) to be set,
since it drives the real agent, not a mock.

Unit tests for the deterministic components (no API key needed):

```bash
pytest tests/ -v
```

### Evaluation results

**Unit tests (deterministic components):** 32/32 passing —
`pytest tests/ -v`.

**Full agent evaluation (live model, `evaluation/run_eval.py`):**
Requires valid `GEMINI_API_KEY` configured in `.env`. Run with:

```bash
python -m evaluation.run_eval
```

| Category | Baseline (pre-fix) | Final |
|---|---|---|
| retrieval | — | *(run to fill in)* |
| groundedness | — | *(run to fill in)* |
| tool-use | — | *(run to fill in)* |
| tool-reliability | — | *(run to fill in)* |
| privacy | — | *(run to fill in)* |
| conversation | — | *(run to fill in)* |
| prompt-security | — | *(run to fill in)* |
| abstention | — | *(run to fill in)* |
| source-conflict | — | *(run to fill in)* |
| multi-source-grounding | — | *(run to fill in)* |
| **overall** | — | *(run to fill in)* |

What I *could* verify directly, with real before/after numbers (see Bug
Diary #1): the international-shipping document's BM25 rank for "ship to
{country}" queries went from **rank 4 of 5, score 2.19** (barely inside the
default `top_k`, and behind an irrelevant internal doc) to **rank 1 of 5,
score 6.67** after adding stemming — tested across Germany/France/Japan/
Brazil. That's a concrete, reproducible retrieval-quality improvement I can
show without a live model call; see `tests/test_kb.py::test_stemming_matches_ship_to_shipping_and_ships`.

## Bug diary

Three real failures found while building this, each reproduced, fixed, and
covered by a regression test.

### 1. Retrieval couldn't match "ship" against "ships"/"shipping"

- **How I found it:** ran the actual visible-case queries through
  `KnowledgeBase.search()` directly (before wiring up the LLM call) and
  printed the ranked results. For "Can you ship an Atlas Weekender to
  Germany?", `06-international-shipping.md` came back 4th of 5, score 2.19
  — a hair's-width above being dropped from context entirely, behind an
  unrelated internal doc scoring 2.35.
- **Root cause:** the tokenizer did exact lowercased word matching with no
  stemming. The query's most important token, "ship", shares zero exact
  matches with the corpus's "ships"/"shipping" — the corpus never contains
  the bare word "ship". So the single word carrying almost all the query's
  meaning contributed nothing to the score.
- **Fix:** added a small suffix-stripping stemmer (`src/kb.py::_stem`) run
  over every token at both index and query time.
- **Regression test:** `tests/test_kb.py::test_stemming_matches_ship_to_shipping_and_ships`
  — checks the international-shipping doc ranks #1 for four different,
  never-seen-before country names (Germany/France/Japan/Brazil), so it isn't
  overfit to one wording.

### 2. A malformed `[[META]]` block silently looked like "no handoff needed"

- **How I found it:** unit-testing `response_parser.parse_response()` with
  text that omitted the metadata trailer entirely (simulating the model
  forgetting the format, or a response getting cut off).
- **Root cause:** the parser defaulted `handoff = False` whenever the regex
  didn't match. A formatting slip and a genuine "everything's fine, no
  handoff" response were indistinguishable to anything downstream — exactly
  the kind of silent failure this assignment is about avoiding.
- **Fix:** the parser now fails **closed**: no parseable `[[META]]` block →
  `handoff = True`, with `handoff_reason` explaining it was a format error.
  A false-positive handoff nudge is a much cheaper mistake than silently
  skipping one.
- **Regression test:**
  `tests/test_response_parser.py::test_missing_meta_block_fails_closed_to_handoff_true`.

### 3. Tool results were serialized as Python reprs, not JSON

- **How I found it:** reading back the exact string that gets handed to the
  model as a `tool_result` content block — it was built with `str(dict)`.
- **Root cause:** `str({"estimated_delivery": None, "requires_human_handoff": False})`
  produces `"{'estimated_delivery': None, 'requires_human_handoff': False}"`
  — Python's `None`/`True`/`False` and single-quoted keys, not JSON's
  `null`/`true`/`false`. It's not guaranteed-invalid to a model, but it's an
  unnecessary, non-standard representation of structured data being fed
  back into the model's own reasoning — exactly the kind of small
  reliability gap that compounds across many turns.
- **Fix:** extracted `agent.serialize_tool_result()`, which uses
  `json.dumps`.
- **Regression test:**
  `tests/test_agent_serialization.py::test_tool_result_is_valid_json_not_python_repr`
  — asserts the output round-trips through `json.loads` and contains no
  Python-literal tokens.

## Observability

Every turn writes structured JSON-lines events to `logs/trace.jsonl`
(`LOG_PATH`): `user_message`, `retrieval` (with per-chunk scores and
authoritative flags), `tool_call` (sanitized input/output only — the tool
layer never even loads the fields that would need redacting), and
`final_response` (answer, sources, handoff, handoff_reason). No secrets are
ever placed in a log event. Real example, captured mid-eval-run before an
auth error:

```json
{"ts": 1787306518.59, "event": "user_message", "session_id": "eval-standard-return-window", "text": "How long does a regular customer have to return an unused backpack?"}
{"ts": 1787306518.59, "event": "retrieval", "session_id": "eval-standard-return-window", "query": "How long does a regular customer have to return an unused backpack?", "retrieved": [{"source": "02-returns-policy-legacy.md#Condition requirements", "score": 6.962, "authoritative": false}, {"source": "01-returns-policy-current.md#Item condition", "score": 6.716, "authoritative": true}, {"source": "01-returns-policy-current.md#Standard return window", "score": 6.582, "authoritative": true}, {"source": "11-product-care.md#Bags and backpacks", "score": 5.745, "authoritative": true}, {"source": "13-support-escalation.md#Recommend human assistance when", "score": 5.736, "authoritative": true}], "conflicts": []}
```

## Known limitations / what I'd improve before production

- **Retrieval query for follow-ups is a shallow heuristic** (current message
  + previous user turn, concatenated) rather than real coreference
  resolution or query rewriting. Works for the supplied "what about Canada?"
  case; would likely miss a follow-up three turns removed from its topic.
  I'd add an explicit query-rewrite step (a cheap model call, or a rule-based
  slot-filling approach) before productionizing.
- **BM25 has no semantic generalization.** Stemming fixed the "ship/
  shipping" gap, but a genuinely novel paraphrase with no lexical overlap at
  all (rather than just a different inflection) would still be missed. At
  production scale I'd add embeddings, and likely a reranker, on top of the
  same precedence/authority filtering logic already in place.
- **Conflict detection is a manually curated register, not automatic
  contradiction detection.** It catches the one conflict this assignment
  ships with. A new conflicting pair added to the KB later wouldn't be
  caught until someone adds it to `config.KNOWN_CONFLICTS`.
- **The `must_include_concepts` eval checks are a keyword-overlap heuristic**
  (`evaluation/run_eval.py::concept_present`), not true semantic
  entailment. It's deterministic and inspectable, but it can both
  false-pass (right words, wrong claim) and false-fail (right claim,
  different words) on edge cases. The hard checks — tool calls/arguments,
  required/forbidden sources, forbidden-string absence, handoff — carry
  the real weight of the suite for exactly this reason.
- **No retry/backoff around the Gemini API call.** A transient network
  error currently just raises. Fine for a take-home CLI; not fine for
  production.
- **Session state is in-memory and per-process** — there's no persistence
  or multi-instance session sharing, which is explicitly out of scope per
  the assignment but worth naming.
- **The stemmer is intentionally blunt** (suffix-stripping, no dictionary),
  so it will occasionally over-stem an irregular word (e.g. "status" →
  "statu"). It's applied consistently at index and query time, so this
  mostly costs a little precision rather than causing wrong matches, but a
  real stemmer (e.g. Porter/Snowball) would be a quick upgrade.

## AI coding tools used

I used Claude (Anthropic) as a pair-programmer throughout — for scaffolding
the retrieval/tool/agent modules, writing the initial test suite, and
drafting this README. One example of a suggestion that was wrong /
incomplete: an early draft of the response parser defaulted to
`handoff=False` when the `[[META]]` block was missing, framed as "sensible
fallback so the CLI doesn't break." That's the exact bug in the diary above
— a plausible-sounding default that actually suppressed a safety-critical
signal. I caught it by deliberately testing malformed model output rather
than only the happy path, and changed it to fail closed instead.

## Demo

*(Add a 2–4 minute GIF or a linked video thumbnail here before submitting,
showing: one KB question with citations, one order lookup, one multi-turn
conversation, one refusal/handoff case, and the evaluation suite running.)*
