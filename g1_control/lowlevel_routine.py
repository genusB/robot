"""Unitree's G1 "Basic Motion Routine" (g1_ankle_swing_example) on LowLevelConnector.

Stage 1 (3 s): move every joint from its current angle to zero.
Stage 2 (3 s): swing both ankles in pitch/roll (PR) mode.
Stage 3: swing the ankle A/B motors directly (AB mode) until --seconds elapse, then damp.

Simulator on this PC (default; e.g. unitree_mujoco with ROBOT = "g1", DDS domain 1):
    .venv\\Scripts\\python.exe -m g1_control.lowlevel_routine
Real robot (hung in its frame, debug mode, built-in motion service released):
    .venv\\Scripts\\python.exe -m g1_control.lowlevel_routine --robot 192.168.123.222 --i-understand-low-level

Simulators model the ankle as pitch/roll joints, so stage 3 is only meaningful on hardware.
Stage 1 interpolates from the pose captured at start; the official example scales the latest
measured pose each tick, which converges to the same zero posture.
"""
import argparse
import math
import time

from .connectors import robot_profile, sim_profile
from .connectors.lowlevel import MODE_AB, MODE_PR, NUM_MOTORS, G1Joint, LowLevelConnector
from .connectors.profiles import SIM_DOMAIN

# Gains from the official example (legs, waist, arms).
KP = [60, 60, 60, 100, 40, 40] * 2 + [60, 40, 40] + [40] * 14
KD = [1, 1, 1, 2, 1, 1] * 2 + [1, 1, 1] + [1] * 14
STAGE_SECONDS = 3.0


def targets(t, start_q):
    """Joint targets and control mode at time t (seconds since start)."""
    q = [0.0] * NUM_MOTORS
    if t < STAGE_SECONDS:
        ratio = min(max(t / STAGE_SECONDS, 0.0), 1.0)
        return [(1.0 - ratio) * v for v in start_q], MODE_PR
    if t < 2 * STAGE_SECONDS:
        s = math.sin(2 * math.pi * (t - STAGE_SECONDS))
        pitch, roll = math.radians(30) * s, math.radians(10) * s
        q[G1Joint.LeftAnklePitch], q[G1Joint.LeftAnkleRoll] = pitch, roll
        q[G1Joint.RightAnklePitch], q[G1Joint.RightAnkleRoll] = pitch, -roll
        return q, MODE_PR
    phase = math.pi * (t - 2 * STAGE_SECONDS)
    a, b = math.radians(30) * math.sin(phase), math.radians(10) * math.sin(phase + math.pi)
    q[G1Joint.LeftAnkleA], q[G1Joint.LeftAnkleB] = a, b
    q[G1Joint.RightAnkleA], q[G1Joint.RightAnkleB] = -a, -b
    return q, MODE_AB


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--address", default="127.0.0.1", help="Simulator DDS bind address (default loopback)")
    parser.add_argument("--domain", type=int, default=SIM_DOMAIN, help="Simulator DDS domain (default 1)")
    parser.add_argument("--robot", metavar="PC_IPV4", help="Real robot: this PC's 192.168.123.x address")
    parser.add_argument("--i-understand-low-level", action="store_true",
                        help="Required with --robot: low-level commands bypass the robot's balance controller")
    parser.add_argument("--rate", type=float, default=500.0, help="rt/lowcmd publish rate in Hz")
    parser.add_argument("--seconds", type=float, default=12.0, help="Total run time before damping")
    args = parser.parse_args(argv)

    if args.robot:
        if not args.i_understand_low_level:
            parser.error("--robot requires --i-understand-low-level.")
        profile = robot_profile(args.robot)
        answer = input("The robot must hang in its frame with debug mode active. Type SUSPENDED to continue: ")
        if answer.strip() != "SUSPENDED":
            print("Not confirmed; nothing was sent.")
            return 1
    else:
        profile = sim_profile(args.address, args.domain)

    print(f"Connecting: {profile.describe()}")
    connector = LowLevelConnector(profile, rate_hz=args.rate)
    connector.start(allow_robot=bool(args.robot))
    try:
        state = connector.wait_for_state(5.0)
        print(f"rt/lowstate received (mode_machine={state.mode_machine}, CRC {'ok' if state.crc_ok else 'not set'}). "
              f"rt/lowcmd readers: {connector.subscribers}")
        start_q, t0, last_print = state.q, time.monotonic(), -1.0
        while (t := time.monotonic() - t0) < args.seconds:
            state = connector.state()
            if state.age > 0.2:
                raise RuntimeError("rt/lowstate stopped arriving; damping.")
            if state.motor_errors:
                raise RuntimeError(f"Motor errors reported: {state.motor_errors}; damping.")
            q, mode = targets(t, start_q)
            connector.command(q, kp=KP, kd=KD, mode_pr=mode)
            if t - last_print >= 0.5:
                rpy = ", ".join(f"{v:+.3f}" for v in state.rpy)
                print(f"t={t:5.2f}s mode={'PR' if mode == MODE_PR else 'AB'} rpy=[{rpy}] lowcmd {connector.stats['publish_hz']} Hz")
                last_print = t
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("Interrupted; damping.")
    except (TimeoutError, RuntimeError) as exc:
        print(exc)
        return 1
    finally:
        connector.close()
        print(f"Done. Published {connector.stats['published']} rt/lowcmd messages; motors left in damping.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
