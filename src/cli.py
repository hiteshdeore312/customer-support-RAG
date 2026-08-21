import sys
import uuid

from . import config
from .agent import Agent, Session


def main():
    if not config.GEMINI_API_KEY:
        print("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    agent = Agent()
    session = Session(session_id=str(uuid.uuid4()))
    print("Aster & Row support agent. Type 'exit' to quit, 'new' to reset the session.\n")

    while True:
        try:
            user_message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_message:
            continue
        if user_message.lower() == "exit":
            break
        if user_message.lower() == "new":
            session = Session(session_id=str(uuid.uuid4()))
            print("(started a new session)\n")
            continue

        result = agent.handle_turn(session, user_message)
        print(f"\nagent> {result.parsed.answer}")
        if result.parsed.sources:
            print(f"sources: {', '.join(result.parsed.sources)}")
        if result.parsed.handoff:
            print(f"[recommends human handoff: {result.parsed.handoff_reason}]")
        print()


if __name__ == "__main__":
    main()
