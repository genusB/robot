"""Precise sleeps on Windows for control and simulation loops.

Python 3.10 sleeps in ~15.6 ms steps on Windows unless the timer period is raised with
timeBeginPeriod(1). Windows 11 also stops honouring that request for processes without a visible
window: measured here, sleep(2 ms) took 2.4 ms for the first ~2 s and 15.5 ms afterwards, a
background simulator ran at 0.64x real time, and a low-level client fell from ~490 to 64 Hz.
SetProcessInformation(ProcessPowerThrottling) opts this process out of that and of EcoQoS, as
Microsoft documents for timing-sensitive processes. With it, sleeps stayed at ~2.5 ms.
"""
import os

_PROCESS_POWER_THROTTLING = 4               # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_THROTTLE_EXECUTION_SPEED = 0x1             # EcoQoS
_THROTTLE_IGNORE_TIMER_RESOLUTION = 0x4


def high_resolution_timer():
    """Raise timer resolution for this process. Returns a callable that restores it."""
    if os.name != "nt":
        return lambda: None
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Explicit types: the default int return would truncate the 64-bit pseudo-handle, and the
    # call would then fail with ERROR_INVALID_HANDLE.
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    mask = _THROTTLE_EXECUTION_SPEED | _THROTTLE_IGNORE_TIMER_RESOLUTION
    state = State(1, mask, 0)  # Control these flags, and turn throttling off for both.
    # Best effort: Windows before 11 lacks these flags, and there timeBeginPeriod alone suffices.
    kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING,
                                   ctypes.byref(state), ctypes.sizeof(state))
    ctypes.windll.winmm.timeBeginPeriod(1)
    return lambda: ctypes.windll.winmm.timeEndPeriod(1)
