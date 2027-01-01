"""Command-line chat loop for the AI agent."""

from ai_agent.agent import Agent

_EXIT_COMMANDS = {"exit", "quit", "/exit", "/quit"}


def main() -> None:
    """Read messages from stdin and print the agent's replies."""
    agent = Agent()
    print("AI Agent. Type a message, or exit to quit.")
    while True:
        try:
            text = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        command = text.strip()
        if not command:
            continue
        if command.lower() in _EXIT_COMMANDS:
            break
        turn = agent.respond(command)
        for event in turn.events:
            print(f"[tool] {event.name}: {event.argument} -> {event.result}")
        print(f"Agent: {turn.text}")
    print("Bye.")


if __name__ == "__main__":
    main()
