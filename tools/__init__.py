"""
MARK-3 Tools Package
====================
Safe, predefined Python functions the AI may call. No unrestricted code
execution is ever allowed — only registered tools with validated arguments.
"""

from tools.calculator import register_calculator
from tools.datetime_tool import register_datetime
from tools.registry import ToolRegistry
from tools.system_info import register_system_info


def build_default_registry() -> ToolRegistry:
    """Create a registry pre-loaded with the Phase 1 demonstration tools."""
    registry = ToolRegistry()
    register_calculator(registry)
    register_datetime(registry)
    register_system_info(registry)
    return registry


__all__ = ["ToolRegistry", "build_default_registry"]
