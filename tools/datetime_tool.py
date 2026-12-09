"""
MARK-3 Date/Time Tool
=====================
Returns the current date and time. Supports the local timezone or an
IANA timezone name (e.g. 'Asia/Kolkata', 'UTC').
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tools.registry import ToolRegistry


def get_current_datetime(timezone: str = "local") -> dict:
    """Return the current date/time in the requested timezone."""
    if timezone in ("local", "", None):
        now = datetime.now()
        tz_name = now.astimezone().tzname() or "local"
    else:
        try:
            now = datetime.now(ZoneInfo(timezone))
            tz_name = timezone
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Unknown timezone: '{timezone}'.") from exc

    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "datetime": now.isoformat(timespec="seconds"),
        "weekday": now.strftime("%A"),
        "timezone": tz_name,
    }


def register_datetime(registry: ToolRegistry) -> None:
    registry.register(
        name="get_current_datetime",
        description="Get the current date and time.",
        parameters={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "'local' or an IANA timezone name such as 'Asia/Kolkata' or 'UTC'.",
                }
            },
            "required": [],
        },
        func=get_current_datetime,
    )
