"""Predefined hand movements, and the movement format shared with custom movements.

A movement is a list of steps. Each step writes registers in this order and then waits:
    {"angles": [6 x -1 or 0..1000],     # ANGLE_SET; -1 leaves that DOF where it is (manual 2.6.11)
     "speed":  [6 x 0..1000] | null,    # SPEED_SET first, if given (1000 = full stroke in 0.6 s)
     "force":  [6 x 0..3000] | null,    # FORCE_SET first, if given (g at the fingertip)
     "hold":   0..30 s,                 # extra pause after the step has arrived
     "timeout": 0.2..30 s}              # give up waiting for arrival after this long
A step has arrived when every DOF it moves is within ARRIVED of its target or stopped at its force
limit (STATUS 3). A step without speed or force keeps the previous step's values; the first step
falls back to the panel's speed and force limit.

Thumb safety: on the real hand the thumb can strike the fingers while both move. Every gesture is
therefore staged: park the thumb (bend and rotation 1000), set the fingers, then bring the thumb in.
Final poses were checked on Unitree's hand model for thumb-to-finger clearance (convex hulls).
"""
from .protocol import GROUPS

ARRIVED = 30
KEEP = -1
PARK = [KEEP] * 4 + [1000, 1000]


def step(angles, hold=0.0, timeout=3.0, speed=None, force=None):
    return {"angles": list(angles), "speed": speed, "force": force, "hold": hold, "timeout": timeout}


def staged(fingers, thumb):
    """Park the thumb, move the fingers, then place the thumb."""
    steps = [step(PARK), step(list(fingers) + [KEEP, KEEP])]
    if list(thumb) != [1000, 1000]:
        steps.append(step([KEEP] * 4 + list(thumb)))
    return steps


def movement(id, label, group, steps, note=""):
    return {"id": id, "label": label, "group": group, "steps": steps, "note": note, "builtin": True}


GESTURES = [
    movement("open", "Open hand", "Poses", [step([1000] * 6)], "All DOFs to 1000."),
    movement("rest", "Relaxed", "Poses", staged([750, 750, 780, 820], [850, 900])),
    movement("fist", "Fist", "Poses", staged([0, 0, 0, 0], [300, 0]), "Thumb folds across the closed fingers last."),
    movement("point", "Point", "Poses", staged([0, 0, 0, 1000], [200, 0])),
    movement("victory", "Victory", "Poses", staged([0, 0, 1000, 1000], [300, 100])),
    movement("three", "Three", "Poses", staged([0, 1000, 1000, 1000], [400, 150])),
    movement("rock", "Rock", "Poses", staged([1000, 0, 0, 1000], [200, 0])),
    movement("call", "Call me", "Poses", staged([1000, 0, 0, 0], [1000, 1000])),
    movement("thumbs_up", "Thumbs up", "Poses", staged([0, 0, 0, 0], [1000, 1000])),
    movement("ok", "OK sign", "Poses", staged([1000, 1000, 1000, 500], [550, 150]), "Thumb and index tips meet."),
    movement("pinch", "Precision pinch", "Grasps", staged([400, 400, 400, 500], [550, 150])),
    movement("power", "Cylinder pre-grasp", "Grasps", staged([450, 450, 450, 450], [600, 250])),
    movement("key", "Key (lateral) grip", "Grasps", staged([200, 200, 200, 250], [350, 1000])),
    movement("wrap", "Wrap grip", "Grasps", staged([0, 0, 0, 0], [1000, 1000]),
             "Fingers wrap an object held against the palm; the thumb stays parked. Holds the simulator's "
             "can, cube and handle."),
]

SEQUENCES = [
    movement("count", "Count 1 to 5", "Sequences", [
        *staged([0, 0, 0, 1000], [200, 0]), step([KEEP] * 6, hold=0.3),
        *staged([0, 0, 1000, 1000], [300, 100]), step([KEEP] * 6, hold=0.3),
        *staged([0, 1000, 1000, 1000], [400, 150]), step([KEEP] * 6, hold=0.3),
        *staged([1000, 1000, 1000, 1000], [400, 150]), step([KEEP] * 6, hold=0.3),
        step([1000] * 6, hold=0.3)], "The thumb parks between counts so extending fingers never pass it."),
    movement("wave", "Finger wave", "Sequences", [
        step([1000] * 6), step([0, 1000, 1000, 1000, KEEP, KEEP]), step([1000, 0, 1000, 1000, KEEP, KEEP]),
        step([1000, 1000, 0, 1000, KEEP, KEEP]), step([1000, 1000, 1000, 0, KEEP, KEEP]), step([1000] * 6)],
        "Little to index, one finger at a time."),
    movement("grasp", "Grasp and release", "Sequences", [
        step([1000] * 6, force=[400] * 6), *staged([0, 0, 0, 0], [300, 0])[1:], step([KEEP] * 6, hold=1.5),
        step([KEEP] * 4 + [1000, 1000]), step([1000] * 6)],
        "Closes with a 400 g force limit, holds 1.5 s, opens. Place the ball or bar in the simulator."),
    movement("pinch_cycle", "Pinch and release", "Sequences", [
        *staged([1000, 1000, 1000, 500], [550, 150]), step([KEEP] * 6, hold=0.8), step([KEEP] * 4 + [1000, 1000]),
        step([1000] * 6)]),
]

BUILTIN = GESTURES + SEQUENCES
BY_ID = {m["id"]: m for m in BUILTIN}
MAX_STEPS = 60


def check_movement(steps):
    """Validate a movement against the manual's ranges. Returns a normalised copy or raises ValueError."""
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"A movement needs 1..{MAX_STEPS} steps.")
    checked = []
    for number, raw in enumerate(steps, 1):
        if not isinstance(raw, dict):
            raise ValueError(f"Step {number} must be an object.")
        try:
            angles = GROUPS["ANGLE_SET"].check(raw.get("angles"))
            speed = None if raw.get("speed") is None else GROUPS["SPEED_SET"].check(raw["speed"])
            force = None if raw.get("force") is None else GROUPS["FORCE_SET"].check(raw["force"])
        except ValueError as exc:
            raise ValueError(f"Step {number}: {exc}") from None
        hold, timeout = raw.get("hold", 0.0), raw.get("timeout", 3.0)
        for name, value, low, high in (("hold", hold, 0, 30), ("timeout", timeout, 0.2, 30)):
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"Step {number}: {name} must be {low}..{high} s.")
        checked.append({"angles": angles, "speed": speed, "force": force, "hold": float(hold), "timeout": float(timeout)})
    return checked


for _m in BUILTIN:  # the built-ins obey the same rules as custom movements
    check_movement(_m["steps"])
