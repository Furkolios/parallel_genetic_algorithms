"""Process-level settings that keep timings comparable on a laptop (D-023)."""

from __future__ import annotations

import sys


def disable_power_throttling() -> bool:
    """Turn off Windows "EcoQoS" throttling for this process.

    Workers and the runner have no window, so Windows 11 may put them on efficiency cores at a low clock speed and
    wall times then jump between runs. Returns True if the setting was applied (always False on other systems).
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _PowerThrottlingState(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        state = _PowerThrottlingState(1, 0x1, 0x0)  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED, throttling off
        process_power_throttling = 4  # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
        return bool(
            kernel32.SetProcessInformation(
                kernel32.GetCurrentProcess(), process_power_throttling, ctypes.byref(state), ctypes.sizeof(state)
            )
        )
    except (AttributeError, OSError):
        return False
