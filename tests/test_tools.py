"""Tests for the demonstration tools (calculator, datetime, system info)."""

import pytest

from tools.calculator import calculate
from tools.datetime_tool import get_current_datetime
from tools.system_info import get_system_info


# --------------------------------------------------------------------- #
# Calculator
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "expression,expected",
    [
        ("45 * 12 + 7", 547),
        ("(10 + 5) / 3", 5),
        ("2 ** 10", 1024),
        ("10 % 3", 1),
        ("-5 + 3", -2),
        ("sqrt(144)", 12),
        ("abs(-7)", 7),
        ("round(3.14159, 2)", 3.14),
        ("pi * 2", pytest.approx(6.283185307179586)),
    ],
)
def test_calculate_valid_expressions(expression, expected):
    out = calculate(expression)
    assert out["expression"] == expression
    assert out["result"] == expected


def test_calculate_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        calculate("1 / 0")


def test_calculate_rejects_code_injection():
    with pytest.raises(ValueError):
        calculate("__import__('os').system('echo hacked')")


def test_calculate_rejects_names_and_strings():
    with pytest.raises(ValueError):
        calculate("x + 1")
    with pytest.raises(ValueError):
        calculate("'hello'")


def test_calculate_rejects_empty_and_long():
    with pytest.raises(ValueError):
        calculate("")
    with pytest.raises(ValueError):
        calculate("1" * 600)


# --------------------------------------------------------------------- #
# Date / time
# --------------------------------------------------------------------- #
def test_datetime_local():
    out = get_current_datetime()
    assert "date" in out and "time" in out and "weekday" in out
    assert len(out["date"]) == 10  # YYYY-MM-DD


def test_datetime_named_timezone():
    out = get_current_datetime("Asia/Kolkata")
    assert out["timezone"] == "Asia/Kolkata"


def test_datetime_invalid_timezone():
    with pytest.raises(ValueError):
        get_current_datetime("Mars/Olympus")


# --------------------------------------------------------------------- #
# System info
# --------------------------------------------------------------------- #
def test_system_info():
    info = get_system_info()
    assert info["os"]
    assert info["python_version"]
    assert info["cpu_count"] >= 1
