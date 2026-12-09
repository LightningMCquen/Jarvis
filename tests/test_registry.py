"""Tests for the tool registry (registration, schemas, validation, execution)."""

import pytest

from tools import build_default_registry
from tools.registry import ToolRegistry


def test_default_registry_has_demo_tools():
    registry = build_default_registry()
    assert set(registry.list_tools()) == {
        "calculate",
        "get_current_datetime",
        "get_system_info",
    }


def test_schemas_are_openai_format():
    registry = build_default_registry()
    schemas = registry.get_schemas()
    assert len(schemas) == 3
    for schema in schemas:
        assert schema["type"] == "function"
        assert "name" in schema["function"]
        assert "parameters" in schema["function"]


def test_execute_calculate_success():
    registry = build_default_registry()
    out = registry.execute("calculate", {"expression": "6 * 7"})
    assert out["success"] is True
    assert out["result"]["result"] == 42


def test_execute_unknown_tool():
    registry = build_default_registry()
    out = registry.execute("launch_rocket", {})
    assert out["success"] is False
    assert "not found" in out["error"]


def test_execute_missing_required_argument():
    registry = build_default_registry()
    out = registry.execute("calculate", {})
    assert out["success"] is False
    assert "Missing required argument" in out["error"]


def test_execute_wrong_argument_type():
    registry = build_default_registry()
    out = registry.execute("calculate", {"expression": 123})
    assert out["success"] is False
    assert "must be of type string" in out["error"]


def test_execute_unexpected_argument():
    registry = build_default_registry()
    out = registry.execute("get_system_info", {"surprise": True})
    assert out["success"] is False
    assert "Unexpected argument" in out["error"]


def test_execute_tool_runtime_error_is_reported_not_raised():
    registry = build_default_registry()
    out = registry.execute("calculate", {"expression": "1 / 0"})
    assert out["success"] is False
    assert "ZeroDivisionError" in out["error"]


def test_duplicate_registration_rejected():
    registry = ToolRegistry()
    registry.register("t", "desc", {"type": "object", "properties": {}}, lambda: 1)
    with pytest.raises(ValueError):
        registry.register("t", "desc", {"type": "object", "properties": {}}, lambda: 2)


def test_decorator_registration():
    registry = ToolRegistry()

    @registry.tool("double", "Doubles a number", {
        "type": "object",
        "properties": {"n": {"type": "number"}},
        "required": ["n"],
    })
    def double(n):
        return n * 2

    out = registry.execute("double", {"n": 21})
    assert out["success"] is True
    assert out["result"] == 42
