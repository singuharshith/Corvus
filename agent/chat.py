"""Interactive, .env-configured agent chat."""

from agent.graph import CorvusAgent
from agent.tools import CorvusTools
from app.cli import build_demo_index


def main() -> None:
    """Run one user-selected question per prompt; Groq is used only when configured."""
    database = build_demo_index("data/agent_chat.db")
    agent = CorvusAgent.from_environment(CorvusTools(database))
    print("Corvus chat. Type 'exit' to quit.")
    try:
        while True:
            question = input("You> ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            try:
                result = agent.ask(question)
            except (RuntimeError, ValueError) as error:
                print(f"Corvus provider error: {error}")
                continue
            print(f"Corvus> {result.answer}")
    finally:
        database.close()


if __name__ == "__main__":
    main()
