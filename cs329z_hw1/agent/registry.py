"""Problem 5 (tool_registry): the toolbox the agent calls into."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]) -> None:
        # dict 會記住放進去的順序，所以 schemas() 可以照登記順序列出
        self._tools: dict[str, ToolSpec] = {}
        self._validators: dict[str, Draft202012Validator] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: ToolSpec) -> None:
        self._tools[tool.name] = tool
        self._validators[tool.name] = Draft202012Validator(tool.parameters)

    def schemas(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self._tools.values()
        ]

    def validate(self, name: str, args: dict) -> ToolResult | None:
        if not isinstance(name, str) or name not in self._tools:
            available = ", ".join(self._tools) or "(none)"
            return ToolResult(
                "unknown_tool", f"Unknown tool {name!r}. Available tools: {available}."
            )
        if not isinstance(args, dict):
            return ToolResult(
                "invalid_args",
                f"Invalid arguments for {name}: expected a JSON object, got {type(args).__name__}.",
            )
        errors = list(self._validators[name].iter_errors(args))
        if errors:
            details = "; ".join(e.message for e in errors)
            return ToolResult("invalid_args", f"Invalid arguments for {name}: {details}.")
        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        rejected = self.validate(name, args)
        if rejected is not None:
            return rejected
        try:
            value = self._tools[name].fn(**args)
        except Exception as exc:
            return ToolResult("tool_error", f"{name} raised {type(exc).__name__}: {exc}")
        return ToolResult("ok", str(value))


def build_registry(tools: list[ToolSpec]) -> Any:
    return ToolRegistry(tools)
