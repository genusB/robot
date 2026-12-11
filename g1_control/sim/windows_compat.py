"""Stand-ins for the Linux-only parts of unitree_sdk2py, used only where the originals fail.

* unitree_sdk2py.utils.thread: RecurrentThread uses timerfd from libc (ctypes.CDLL(None)), which
  cannot even be imported on Windows. Unitree's G1 low-level example and the unitree_mujoco bridge
  both depend on it.
* pygame: unitree_mujoco's bridge imports it unconditionally, but needs it only for a gamepad.
"""
import importlib
import sys
import threading
import time
import types


class Thread:
    def __init__(self, target=None, name=None, args=(), kwargs=None):
        self._thread = threading.Thread(target=target, name=name, args=args, kwargs=kwargs or {}, daemon=True)

    def Start(self):
        self._thread.start()

    def Wait(self, timeout=None):
        self._thread.join(timeout)

    def GetId(self):
        return self._thread.ident

    def GetNativeId(self):
        return self._thread.native_id


class RecurrentThread(Thread):
    """Calls target every interval seconds on deadlines (no burst catch-up), like the SDK version."""

    def __init__(self, interval=1.0, target=None, name=None, args=(), kwargs=None):
        self._quit = False
        self._interval = interval if interval and interval > 0 else 0.0
        self._target, self._args, self._kwargs = target, args, kwargs or {}
        super().__init__(target=self._loop, name=name)

    def Wait(self, timeout=None):
        self._quit = True
        super().Wait(timeout)

    def _loop(self):
        next_tick = time.perf_counter()
        while not self._quit:
            try:
                self._target(*self._args, **self._kwargs)
            except Exception as exc:
                print(f"[RecurrentThread] target raised {type(exc).__name__}: {exc}")
            if not self._interval:
                continue
            next_tick += self._interval
            now = time.perf_counter()
            if next_tick < now:
                next_tick = now
            time.sleep(next_tick - now)


def raise_timer_resolution():
    """Precise sleeps for the simulator, also when started in the background (see connectors/timing.py)."""
    from ..connectors.timing import high_resolution_timer
    high_resolution_timer()


def install(need_pygame=False):
    """Install stand-ins for modules that fail to import here. Returns the names replaced."""
    replaced = []
    try:
        importlib.import_module("unitree_sdk2py.utils.thread")
    except (OSError, TypeError, AttributeError):
        module = types.ModuleType("unitree_sdk2py.utils.thread")
        module.Thread, module.RecurrentThread = Thread, RecurrentThread
        sys.modules["unitree_sdk2py.utils.thread"] = module
        replaced.append("unitree_sdk2py.utils.thread")
    if not need_pygame:
        try:
            importlib.import_module("pygame")
        except ImportError:
            sys.modules["pygame"] = types.ModuleType("pygame")
            replaced.append("pygame")
    return replaced
