"""Console commands, named as in Unitree's G1 Remote Control User Manual (v1.3, June 2025) and mapped
to verified primitives of the installed SDK. No raw user-supplied RPC IDs.

FSM ids are those of Unitree's Sport Services page (GetFsmId / SetFsmId); the allowed mode switches
follow the manual's mode-switch diagram: power on -> Zero Torque -> Damping -> Lock Stand ->
Main Operation Control (R1 + X), with Squat / Seated as position modes and Squat Switch / Lying And
Standing as recoveries into Main Operation Control.
"""
from dataclasses import asdict, dataclass, field

FSM_NAMES = {
    0: "Zero Torque Mode", 1: "Damping Mode", 2: "Squat Mode", 3: "Seated Mode", 4: "Lock Stand",
    500: "Main Operation Control", 501: "Main Operation Control (3-DoF waist)",
    702: "Lying And Standing", 706: "Squat Switch", 801: "Run Control", 802: "Run Control",
    1000: "User Control", 1001: "Adaptive Stand-up",
}
MOTION_MODES = frozenset({500, 501, 801, 802})   # walking/running: velocity, gait and gestures
POSITION_MODES = frozenset({2, 3, 4})            # no balance control

# Documented ways into each mode: {target: modes it can be entered from}; None means any mode.
ENTRY = {
    0: frozenset({1}),                         # Damping --L2+Y--> Zero Torque
    1: None,                                   # L2+B from anywhere
    2: frozenset({1, 3, 4}) | MOTION_MODES,    # L2+DOWN
    3: frozenset({1, 2, 4}) | MOTION_MODES,    # L2+LEFT
    4: frozenset({1, 2, 3}),                   # L2+UP: from Damping or another position mode
    500: frozenset({4}) | MOTION_MODES,        # R1+X from Lock Stand ("Get Ready")
    702: frozenset({1}) | MOTION_MODES,        # L2+X: lying boot, or lie down from Main Operation Control
    706: frozenset({1, 706}) | MOTION_MODES,   # L2+A: squatting boot, squat down, stand back up
}


def fsm_name(fsm):
    return FSM_NAMES.get(fsm, f"FSM {fsm}") if fsm is not None else "unknown"


@dataclass(frozen=True)
class Action:
    id: str
    label: str
    group: str
    method: str
    args: tuple = ()
    caution: str = ""
    note: str = ""
    remote: str = ""                       # button combination on Unitree's R3 remote
    no_confirm_from: tuple = ()            # modes in which the caution does not apply
    allowed_from: tuple = field(default=None)  # None: any mode

    def allowed(self, fsm):
        return self.allowed_from is None or fsm in self.allowed_from


def _mode(id, label, group, fsm, remote, caution="", note="", no_confirm_from=()):
    entry = ENTRY[fsm]
    return Action(id, label, group, "SetFsmId", (fsm,), caution, note, remote, tuple(no_confirm_from),
                  None if entry is None else tuple(sorted(entry)))


def _motion(id, label, group, method, args, remote="", caution="", note=""):
    return Action(id, label, group, method, args, caution, note, remote, (), tuple(sorted(MOTION_MODES)))


ACTION_LIST = [
    # Start-up sequence (manual: boot -> Damping Mode -> Lock Stand -> Main Operation Control)
    _mode("damp", "Damping Mode", "Start-up", 1, "L2 + B",
          "Motors stop active motion and resist movement. A standing robot loses balance: support it first.",
          no_confirm_from=(0, 1)),
    _mode("lock_stand", "Lock Stand", "Start-up", 4, "L2 + ↑",
          "Ready mode: the robot slowly moves into its standing posture, without balance control. "
          "Keep it on the gantry (support band) and lower it until both feet are flat on the ground."),
    _mode("start", "Main Operation Control", "Start-up", 500, "R1 + X",
          "The robot starts balancing and may take steps. Both feet must be flat on the ground with the "
          "gantry slack; remove the support only once it stands on its own."),
    # Position modes and recoveries
    _mode("squat_mode", "Squat Mode", "Position", 2, "L2 + ↓",
          "The robot slowly squats without balance control. Keep it supported."),
    _mode("sit", "Seated Mode", "Position", 3, "L2 + ←",
          "The robot slowly sits without balance control. Place a seat behind it and keep it supported."),
    _mode("squat_stand", "Squat Switch", "Position", 706, "L2 + A",
          "Squats down from, or stands back up into, Main Operation Control. Keep the area clear.",
          "From Damping Mode only when the robot squats on flat, hard ground (manual's squatting boot)."),
    _mode("lie_stand", "Lying And Standing", "Position", 702, "L2 + X",
          "The robot gets up from lying face up, or lies down. Needs flat, hard ground and a clear area.",
          "From Damping Mode only when the robot lies on flat, hard ground (manual's lying boot)."),
    _mode("zero", "Zero Torque Mode", "Protection", 0, "L2 + Y",
          "All motors go limp with no damping. Only from Damping Mode; the robot must be supported or seated."),
    # Main Operation Control functions
    _motion("balanced", "Standing", "Gait", "SetBalanceMode", (0,), "START",
            note="Stands still at zero command; steps when moving or pushed."),
    _motion("stepping", "Keep Stepping", "Gait", "SetBalanceMode", (1,), "START ×2",
            "The robot keeps stepping in place. Unitree marks this as not recommended."),
    _motion("high", "High Stand", "Gait", "SetStandHeight", (4294967295,),
            note="SDK HighStand(); no remote button."),
    _motion("low", "Low Stand", "Gait", "SetStandHeight", (0,), note="SDK LowStand(); no remote button."),
    # Interactive functions
    _motion("wave", "Wave Hand", "Gestures", "SetTaskId", (0,), "SELECT + Y"),
    _motion("wave_turn", "Turn Around And Waves Hand", "Gestures", "SetTaskId", (1,), "SELECT + X",
            "The robot turns on the spot while waving. Leave room around its feet and arms."),
    _motion("handshake_start", "Handshake", "Gestures", "SetTaskId", (2,), "SELECT + A"),
    _motion("handshake_end", "End Handshake", "Gestures", "SetTaskId", (3,), "SELECT + A",
            note="Second stage of the SDK's ShakeHand(); the remote toggles both with one button."),
]

# From unitree_sdk2py/g1/arm/g1_arm_action_client.py. Availability is queried on connect.
for name, action_id in [
    ("release arm", 99), ("two-hand kiss", 11), ("left kiss", 12),
    ("right kiss", 13), ("hands up", 15), ("clap", 17), ("high five", 18),
    ("hug", 19), ("heart", 20), ("right heart", 21), ("reject", 22),
    ("right hand up", 23), ("x-ray", 24), ("face wave", 25),
    ("high wave", 26), ("shake hand", 27),
]:
    ACTION_LIST.append(_motion(f"arm_{action_id}", name.capitalize(), "Arm library", "ExecuteAction",
                               (action_id,), note="Requires this action ID in the robot's returned action "
                               "list. Release arm ends held poses."))

ACTIONS = {action.id: action for action in ACTION_LIST}
UNAVAILABLE = [
    {"label": "Run Control (R2 + A)", "reason": "FSM 801/802 on the Sport Services page. The console keeps walking speeds (0.3 m/s) and does not offer running."},
    {"label": "Low / High Speed Mode (double-click L2 / L1)", "reason": "SetSpeedMode caps running speed (0: 1.0, 1: 2.0, 2: 2.7, 3: 3.0 m/s). This console keeps its own 0.3 m/s limit and does not raise it."},
    {"label": "Offset Compensation (R1 + arrows)", "reason": "No SDK primitive found in the installed Python SDK."},
    {"label": "R1 + Y (3-DoF waist Main Operation Control)", "reason": "FSM 501, only for the 3-DoF waist structure. Not offered until verified on your robot's waist."},
    {"label": "Forward / Backward Lean (START + ↑/↓, Run Control)", "reason": "No verified SDK equivalent."},
    {"label": "Dance, kung fu and other Mimic motions", "reason": "Firmware/action-package specific. Newer firmware lists Mimic dances via GetMimicMotion and SetFsmId(550 + API id); not in the installed Python SDK."},
    {"label": "Debug Mode (L2 + R2)", "reason": "Stops the motion control program for low-level development. Use g1_control.connectors.lowlevel / lowlevel_routine, which default to a simulator and refuse a robot whose motion service is active."},
]


def catalog():
    return [asdict(action) for action in ACTION_LIST]
