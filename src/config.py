"""Central configuration. Reads from environment / .env."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
KB_DIR = ROOT_DIR / "knowledge-base"
ORDERS_PATH = ROOT_DIR / "data" / "orders.json"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
MODEL_NAME = os.environ.get("MODEL_NAME", "gemini-2.5-flash")
MAX_TOOL_ITERATIONS = int(os.environ.get("MAX_TOOL_ITERATIONS", "3"))
RETRIEVAL_TOP_K = int(os.environ.get("RETRIEVAL_TOP_K", "5"))
LOG_PATH = os.environ.get("LOG_PATH", str(ROOT_DIR / "logs" / "trace.jsonl"))

# The escalation/handoff rules document is authored for the AGENT, not the
# customer (audience: internal). We fold it directly into the system prompt
# at startup rather than treating it as a retrievable customer-facing source.
ESCALATION_DOC = KB_DIR / "13-support-escalation.md"

# Manually curated register of document pairs that are known to genuinely
# conflict as *current, active, official* sources. This lets us flag a
# conflict deterministically at retrieval time instead of hoping the model
# notices on its own. See README "Design decisions" for why this is a
# register rather than an automated contradiction-detector.
KNOWN_CONFLICTS = [
    {"docs": ("11-product-care.md", "12-breeze-tumbler-product-card.md"),
     "topic": "breeze tumbler dishwasher safety"},
]
