"""Chat in the terminal: python -m app.cli"""

import uuid

from app.agent import ask, build_graph


def main():
    """Run an interactive conversation until the user leaves."""
    graph = build_graph()
    session_id = str(uuid.uuid4())
    print("Customer support agent. Type 'exit' to quit.")
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"exit", "quit"}:
            break
        if message:
            reply, tools_used = ask(graph, message, session_id)
            if tools_used:
                print(f"[tools: {', '.join(tools_used)}]")
            print(f"Agent: {reply}")


if __name__ == "__main__":
    main()
