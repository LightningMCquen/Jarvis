"""
MARK-3 Tool Registry
====================
Central registry of approved tools. Responsibilities:
  * Register tools with name, description and JSON parameter schema.
  * Export schemas in OpenAI function-calling format.
  * Validate arguments before execution.
  * Execute tools safely and return structured results/errors.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from utils.errors import ToolNotFoundError, ToolValidationError
from utils.logger import get_logger

logger = get_logger(__name__)

_TYPE_MAP = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


class ToolRegistry:
    """Registry of callable tools available to the AI."""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #
    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        func: Callable[..., Any],
    ) -> None:
        """Register a tool. `parameters` is a JSON-schema-style dict."""
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        self._tools[name] = {
            "name": name,
            "description": description,
            "parameters": parameters,
            "func": func,
        }
        logger.debug("Tool registered: %s", name)

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator form of register()."""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self.register(name, description, parameters, func)
            return func

        return decorator

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def list_tools(self) -> list[str]:
        return sorted(self._tools.keys())

    def get_schemas(self) -> list[dict[str, Any]]:
        """Return tool schemas in OpenAI function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            }
            for tool in self._tools.values()
        ]

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #
    def execute(self, name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        Execute a tool by name with validated arguments.

        Always returns a structured dict:
            {"success": True,  "result": <value>}
            {"success": False, "error": "<message>"}
        """
        arguments = arguments or {}
        if name not in self._tools:
            available = ", ".join(self.list_tools()) or "none"
            return {
                "success": False,
                "error": f"Tool '{name}' not found. Available tools: {available}.",
            }

        tool = self._tools[name]
        try:
            self._validate(tool, arguments)
            result = tool["func"](**arguments)
            logger.info("Tool executed: %s(%s)", name, arguments)
            return {"success": True, "result": result}
        except ToolValidationError as exc:
            return {"success": False, "error": f"Validation error: {exc}"}
        except Exception as exc:  # tool runtime errors are reported, not raised
            logger.warning("Tool '%s' failed: %s", name, exc)
            return {"success": False, "error": f"{type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate(tool: dict[str, Any], arguments: dict[str, Any]) -> None:
        schema = tool["parameters"]
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        for field_name in required:
            if field_name not in arguments:
                raise ToolValidationError(
                    f"Missing required argument '{field_name}' for tool '{tool['name']}'."
                )

        for field_name, value in arguments.items():
            if field_name not in properties:
                raise ToolValidationError(
                    f"Unexpected argument '{field_name}' for tool '{tool['name']}'."
                )
            expected_type = properties[field_name].get("type")
            if expected_type and expected_type in _TYPE_MAP:
                # bool is a subclass of int — guard against bool/int confusion
                if expected_type in ("integer", "number") and isinstance(value, bool):
                    raise ToolValidationError(
                        f"Argument '{field_name}' must be of type {expected_type}."
                    )
                if not isinstance(value, _TYPE_MAP[expected_type]):
                    raise ToolValidationError(
                        f"Argument '{field_name}' must be of type {expected_type}, "
                        f"got {type(value).__name__}."
                    )
