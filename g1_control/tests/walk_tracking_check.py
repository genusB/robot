"""How closely the simulated G1 walks at the velocity it is commanded (scripted, headless, no DDS).

Builds the simulator's G1 with both hands (as `python -m g1_control.sim.mujoco_g1 --hands`), runs
the manual's start-up, releases the band, then for each command sends SetVelocity ten times a second
(0.35 s each, like the console's drive pad) for WALK seconds, and zero for STOP seconds. Measured:
* speed along each axis of the robot's own frame, averaged over the last WINDOW seconds of the walk;
* how far it moved and turned after the zero command;
* the lowest pelvis height (a fall drops it below 0.5 m).
Cases: forward, backward, sideways and turning at 0.1-0.3 m/s and 0.4 rad/s, two combined, and two
reversals without a stop. They run one after another on one robot, so what the motion service learns
carries over; --shuffle runs them in another order. Arm poses (both = rest and down): the hands' rest
pose; arms hanging straight down driven over rt/arm_sdk (weight 1, the camera teleoperation's gains),
as when a person stands with their arms down; swing, which also raises them forward and back.

    .venv\\Scripts\\python.exe -m g1_control.tests.walk_tracking_check [--arms rest|down|swing|both|all] [--only NAME] [--shuffle SEED]

Exits 1 if any case misses: tracking within 20% (of 0.1 m/s at least), drift on the other axes under
0.03 m/s (0.05 rad/s for yaw), a stop within about 0.1 m (0.12), no fall.
"""
import argparse
import json
import math
import sys
import time

import numpy as np

DT = 0.005
WALK, WINDOW, STOP = 7.0, 4.0, 4.0
CASES = [("forward 0.1", (0.1, 0, 0)), ("forward 0.3", (0.3, 0, 0)),
         ("back 0.1", (-0.1, 0, 0)), ("back 0.3", (-0.3, 0, 0)),
         ("left 0.15", (0, 0.15, 0)), ("right 0.3", (0, -0.3, 0)),
         ("turn left 0.4", (0, 0, 0.4)), ("turn right 0.4", (0, 0, -0.4)),
         ("forward 0.15", (0.15, 0, 0)), ("back 0.15", (-0.15, 0, 0)), ("left 0.3", (0, 0.3, 0)),
         ("forward + turn", (0.3, 0, 0.4)), ("back-left + turn", (-0.15, 0.15, -0.3)),
         ("fwd 0.3 -> back 0.3", (-0.3, 0, 0), (0.3, 0, 0)), ("left -> right 0.3", (0, -0.3, 0), (0, 0.3, 0))]
LEAD = 3.0          # seconds of the case's first command, when it has one, before the measured one
# Arms hanging straight down as the camera teleoperation's retargeter solves them (shoulder pitch,
# roll, yaw, elbow; wrists 0), slots 12..28 of rt/arm_sdk with the waist at 0. "swing" raises them
# forward to shoulder pitch SWING_PITCH and back every SWING seconds.
ARMS_DOWN = np.array([0, 0, 0, 0.006, -0.169, -1.488, 1.639, 0, 0, 0, 0.006, 0.169, 1.488, 1.639, 0, 0, 0])
SWING_PITCH = -0.3   # (0.6 rad every 5 s makes the simulated robot fall, with or without the correction)
ARMS_FORWARD = ARMS_DOWN + np.where(np.isin(np.arange(17), (3, 10)), SWING_PITCH, 0.0)
SWING = 8.0
SDK_KP = np.array([150.0] * 3 + [60.0, 60.0, 40.0, 40.0, 20.0, 20.0, 20.0] * 2)
SDK_KD = np.array([4.0] * 3 + [1.5, 1.5, 1.0, 1.0, 0.5, 0.5, 0.5] * 2)
TOLERANCE, MIN_TOLERANCE, DRIFT, YAW_DRIFT, STOP_DISTANCE = 0.2, 0.02, 0.03, 0.05, 0.12


class Band:
    """Same spring-damper as unitree_mujoco's ElasticBand."""
    def __init__(self, length):
        self.point, self.length, self.enable = np.array([0.0, 0.0, 3.0]), length, True

    def Advance(self, x, dx):
        delta = self.point - x
        distance = np.linalg.norm(delta)
        direction = delta / distance
        return (200 * (distance - self.length) - 100 * np.dot(dx, direction)) * direction


def _yaw(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Rig:
    def __init__(self, arms):
        import mujoco
        from g1_control.sim import g1_hands
        from g1_control.sim.inspire_hand import HandEmulator
        from g1_control.sim.motion_service import SimMotionService
        from g1_control.sim.mujoco_g1 import HOVER_BAND, physics_step
        from g1_control.sim.objects import Objects
        from g1_control.tests.test_mujoco_sim import REPO
        self.mujoco, self.physics_step = mujoco, physics_step
        self.model, drivers = g1_hands.build(REPO / "unitree_robots" / "g1" / "scene_29dof.xml")
        self.model.opt.timestep = DT
        self.data = mujoco.MjData(self.model)
        hands = {side: HandEmulator(self.model, self.data, drivers[side], side) for side in g1_hands.SIDES}
        objects = Objects(self.model, self.data, hands=tuple(hands), grips={s: (lambda h=h: h.forces) for s, h in hands.items()})
        self.extras = [h.step for h in hands.values()] + [lambda dt: objects.step()]
        self.band = Band(HOVER_BAND)
        self.torso = self.model.body("torso_link").id
        self.service = SimMotionService(self.model, self.data, self.band, arms_rest=g1_hands.arms_rest())
        self.arms, self.lowest, self.sdk_weight = arms, 1.0, 0.0

    def rpc(self, handler, data):
        return handler(json.dumps(data))[0]

    def run(self, seconds, velocity=None, sample=None):
        for i in range(int(round(seconds / DT))):
            if i % 20 == 0:
                if velocity is not None:
                    self.service.set_velocity(json.dumps({"velocity": list(map(float, velocity)), "duration": 0.35}))
                if self.arms != "rest":
                    self._arm_sdk()
            if sample and i % 20 == 0:
                sample()
            self.physics_step(self.mujoco, self.model, self.data, self.band, self.torso, self.service, DT, self.extras)
            if not self.band.enable:
                self.lowest = min(self.lowest, float(self.data.qpos[2]))

    def _arm_sdk(self):
        """rt/arm_sdk at 10 Hz (well within ARM_SDK_STALE), weight ramped in over 1 s like the teleop."""
        if self.service.fsm != 500:
            return
        self.sdk_weight = min(1.0, self.sdk_weight + 0.1)
        q = ARMS_DOWN
        if self.arms == "swing":
            q = ARMS_DOWN + (ARMS_FORWARD - ARMS_DOWN) * 0.5 * (1 - math.cos(2 * math.pi * self.data.time / SWING))
        self.service.arm_sdk = {"q": q.copy(), "kp": SDK_KP, "kd": SDK_KD, "weight": self.sdk_weight,
                                "at": self.service.clock()}

    def start_up(self):
        from g1_control.sim.mujoco_g1 import FLOOR_BAND
        assert self.rpc(self.service.set_fsm_id, {"data": 1}) == 0
        self.run(0.5)
        assert self.rpc(self.service.set_fsm_id, {"data": 4}) == 0
        self.run(4.5)
        self.band.length = FLOOR_BAND
        self.run(1.5)
        assert self.rpc(self.service.set_fsm_id, {"data": 500}) == 0
        self.run(3.0)   # (released 0.5 s after, the robot with hands can stumble: it is still settling)
        self.band.enable = False
        self.run(4.0)

    def pose(self):
        return float(self.data.qpos[0]), float(self.data.qpos[1]), _yaw(self.data.qpos[3:7])

    def measure(self, command, lead=None):
        """Walk at `command` (after `lead`), then stop. Returns speeds in the robot's frame and the stop."""
        if lead is not None:
            self.run(LEAD, velocity=lead)
        samples = []
        self.run(WALK, velocity=command, sample=lambda: samples.append((float(self.data.time),) + self.pose()))
        t0 = samples[-1][0] - WINDOW
        window = [s for s in samples if s[0] >= t0] + [(float(self.data.time),) + self.pose()]
        forward = left = turned = 0.0
        for (_, x0, y0, a0), (_, x1, y1, a1) in zip(window, window[1:]):
            heading = a0 + 0.5 * math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
            dx, dy = x1 - x0, y1 - y0
            forward += dx * math.cos(heading) + dy * math.sin(heading)
            left += -dx * math.sin(heading) + dy * math.cos(heading)
            turned += math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
        span = window[-1][0] - window[0][0]
        x, y, yaw = self.pose()
        self.run(STOP, velocity=(0, 0, 0))
        x1, y1, yaw1 = self.pose()
        return {"speed": (forward / span, left / span, turned / span),
                "stop": math.hypot(x1 - x, y1 - y), "stop_turn": math.degrees(math.atan2(math.sin(yaw1 - yaw), math.cos(yaw1 - yaw))),
                "balance": self.service.status()["balance"]}


def judge(command, result):
    problems = []
    for axis, (wanted, got) in enumerate(zip(command, result["speed"])):
        name = ("forward", "left", "yaw")[axis]
        if wanted:
            if abs(got - wanted) > max(TOLERANCE * abs(wanted), MIN_TOLERANCE):
                problems.append(f"{name} {got:+.3f} for {wanted:+.2f}")
        elif abs(got) > (YAW_DRIFT if axis == 2 else DRIFT):
            problems.append(f"{name} drift {got:+.3f}")
    if result["stop"] > STOP_DISTANCE:
        problems.append(f"stopped after {result['stop']:.2f} m")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", choices=("rest", "down", "swing", "both", "all"), default="both")
    parser.add_argument("--only", help="run only cases whose name contains this")
    parser.add_argument("--shuffle", type=int, metavar="SEED", help="run the cases in a random order (each starts from another state)")
    args = parser.parse_args(argv)
    cases = list(CASES)
    if args.shuffle is not None:
        np.random.default_rng(args.shuffle).shuffle(cases)
    failed = 0
    for arms in {"both": ("rest", "down"), "all": ("rest", "down", "swing")}.get(args.arms, (args.arms,)):
        started = time.perf_counter()
        rig = Rig(arms)
        rig.start_up()
        print(f"arms {arms}: stood up, balance {rig.service.status()['balance']}, pelvis z {rig.data.qpos[2]:.3f}", flush=True)
        for name, command, *lead in cases:
            if args.only and args.only not in name:
                continue
            result = rig.measure(command, *lead)
            problems = judge(command, result)
            if rig.lowest < 0.5:
                problems.append(f"fell (pelvis {rig.lowest:.2f} m)")
            failed += bool(problems)
            f, l, w = result["speed"]
            print(f"  {name:15s} forward {f:+.3f} left {l:+.3f} yaw {w:+.3f}  stop {result['stop']:.3f} m "
                  f"{result['stop_turn']:+5.1f} deg ({result['balance']})  {'; '.join(problems) or 'ok'}", flush=True)
            if rig.lowest < 0.5:
                break
        print(f"  ({time.perf_counter() - started:.0f} s)", flush=True)
    print("FAILED" if failed else "all ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
