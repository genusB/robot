"""In-process stand-in for the robot's motion service, for controller tests (no DDS traffic).

Follows the documented mode switches (catalog.ENTRY) and refuses others with 3205, as the
simulated motion service does.
"""
from g1_control.catalog import ENTRY, MOTION_MODES
from g1_control.transport import HIGH_LEVEL_METHODS


class FakeSDK:
    methods = HIGH_LEVEL_METHODS
    profile = None
    backend = "service"

    def __init__(self, fsm=0):
        self.fsm = fsm
        self.velocity = [0, 0, 0]
        self.calls = []
        self.fail = None

    def call(self, method, args):
        self.calls.append((method, args))
        if method == self.fail:
            return 3104
        if method == "GetFsmId":
            return 0, self.fsm
        if method == "GetActionList":
            return 0, list(range(11, 28)) + [99]
        if method == "SetFsmId":
            allowed = ENTRY.get(args[0], ())
            if allowed is not None and self.fsm not in allowed:
                return 3205
            self.fsm = args[0]
        if method in ("SetVelocity", "SetBalanceMode", "SetStandHeight", "SetTaskId", "ExecuteAction"):
            if method == "SetVelocity":
                self.velocity = list(args[:3])
            elif self.fsm not in MOTION_MODES:
                return 3205
        return 0

    def walk_ready(self):
        """Put the fake robot in Main Operation Control, as after the start-up sequence."""
        self.fsm = 500
        return self
