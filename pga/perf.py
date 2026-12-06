"""Process-level settings that keep timings comparable on a laptop (D-023)."""

from __future__ import annotations

import sys


def disable_power_throttling() -> bool:
    """Opt this process out of Windows "EcoQoS" execution-speed throttling of background processes.

    Workers and the runner have no visible window, so Windows 11 may run them on efficiency cores at low clock
    speed, which makes wall times swing between runs. Returns True if the setting was applied (always False off Windows).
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
