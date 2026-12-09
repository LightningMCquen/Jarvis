"""
MARK-3 System Information Tool
==============================
Reports basic host information: OS, Python version, CPU count and memory.
Uses psutil when available, with graceful fallback otherwise.
"""

from __future__ import annotations

import os
import platform
import sys

from tools.registry import ToolRegistry


def get_system_info() -> dict:
    """Return basic system information about the host running MARK-3."""
    info = {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["memory_total_gb"] = round(vm.total / 1e9, 2)
        info["memory_used_percent"] = vm.percent
    except ImportError:
        info["memory"] = "psutil not installed (pip install psutil)"
    return info


def register_system_info(registry: ToolRegistry) -> None:
    registry.register(
        name="get_system_info",
        description="Get basic information about the host system (OS, CPU, memory).",
        parameters={"type": "object", "properties": {}, "required": []},
        func=get_system_info,
    )
