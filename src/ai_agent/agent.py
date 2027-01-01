"""A small agent loop that can call tools."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ai_agent.tools import Tool, calculator_tool, parse_expression

_MAX_STEPS = 3
_MATH_INTENT = re.compile(
    r"\b(calc|calculate|compute|what(?:'s| is)|how much is|evaluate)\b",
    re.IGNORECASE,
)
_MATH_SPAN = re.compile(r"[0-9.+\-*/%()\s]+")
_EXPLICIT_CALC = re.compile(r"^/(?:calc|calculate)(?:\s+(.*))?$", re.IGNORECASE)


@dataclass(frozen=True)
class ToolEvent:
    """One tool call made while answering a message."""

    name: str
    argument: str
    result: str


@dataclass(frozen=True)
class Turn:
    """The agent's reply for one user message."""

    text: str
    events: tuple[ToolEvent, ...] = ()


@dataclass
class _ToolCall:
    name: str
    argument: str


@dataclass
class _Final:
    text: str


@dataclass
class Agent:
    """Chat agent that plans a reply, calls a tool when needed, then answers.

    The planner runs locally, so the chat loop works without an API key.
    """

    tools: dict[str, Tool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tools:
            tool = calculator_tool()
            self.tools = {tool.name: tool}

    def respond(self, user_text: str) -> Turn:
        """Answer one user message, calling tools when the plan asks for them."""
        events: list[ToolEvent] = []
        current = user_text.strip()
        tool_argument = ""
        for _ in range(_MAX_STEPS):
            action = self._plan(current, tool_argument)
            if isinstance(action, _Final):
                return Turn(action.text, tuple(events))
            tool = self.tools.get(action.name)
            if tool is None:
                return Turn(f"I don't have a tool named {action.name}.", tuple(events))
            try:
                result = tool.run(action.argument)
            except ValueError as exc:
                result = f"error: {exc}"
            events.append(ToolEvent(action.name, action.argument, result))
            tool_argument = action.argument
            current = result
        return Turn("I stopped after too many steps.", tuple(events))

    def _plan(self, current: str, tool_argument: str) -> _ToolCall | _Final:
        if tool_argument:
            if current.startswith("error:"):
                reason = current.removeprefix("error:").strip()
                return _Final(f"I couldn't calculate that: {reason}.")
            return _Final(f"{tool_argument} = {current}")

        explicit = _EXPLICIT_CALC.fullmatch(current)
        if explicit is not None:
            argument = (explicit.group(1) or "").strip()
            if not argument:
                return _Final("Usage: /calc 2 + 2")
            if "calculator" not in self.tools:
                return _Final("The calculator tool is not available.")
            return _ToolCall("calculator", argument)

        expression = _expression_from_message(current)
        if expression is not None and "calculator" in self.tools:
            return _ToolCall("calculator", expression)
        return _Final(_chat_reply(current, self.tools))


def _expression_from_message(text: str) -> str | None:
    whole = text.strip().rstrip("?.!").strip()
    if _is_math(whole):
        return whole
    if _MATH_INTENT.search(text) is None:
        return None
    for match in _MATH_SPAN.finditer(text):
        candidate = match.group(0).strip()
        if _is_math(candidate):
            return candidate
    return None


def _is_math(text: str) -> bool:
    if not any(operator in text for operator in "+-*/%"):
        return False
    if not any(char.isdigit() for char in text):
        return False
    try:
        parse_expression(text)
    except ValueError:
        return False
    return True


def _chat_reply(text: str, tools: dict[str, Tool]) -> str:
    lowered = text.lower().strip()
    if lowered in {"help", "/help", "?"}:
        lines = ["I can chat and call tools."]
        for tool in tools.values():
            lines.append(f"- {tool.name}: {tool.description}")
        lines.append("Give me an expression like (2 + 3) * 4, or type exit to quit.")
        return "\n".join(lines)
    if re.match(r"^(hi|hello|hey)\b", lowered):
        return "Hello. Ask me something, or give me a calculation like 12 / 3."
    if lowered in {"thanks", "thank you"}:
        return "You're welcome."
    return "I can chat a little and use the calculator. Try: what is (2 + 3) * 4"
