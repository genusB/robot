"""Velocity commands for unitree_sim_isaaclab "Wholebody" tasks (e.g. Isaac-Move-Cylinder-G129-Dex1-Wholebody).

That simulator runs a locomotion policy and reads std_msgs String_ on rt/run_command/cmd containing
a Python list literal "[vx, vy, vyaw, height]". This mirrors its own send_commands_keyboard.py,
which publishes [x_vel, -y_vel, -yaw_vel, 0.8 + crouch] at ~100 Hz on DDS domain 1. Its key mapping
(A = -y_vel, Z = -yaw_vel) means the published values use the usual robot convention:
+vx forward, +vy left, +vyaw counter-clockwise (left turn). Height ranges 0.3-0.8 m.

The simulator keeps the last value it received, so a zero must be published to stop.
"""
import math

RUN_COMMAND_TOPIC = "rt/run_command/cmd"
DEFAULT_HEIGHT = 0.8
MIN_HEIGHT = 0.3


def encode(vx, vy, vyaw, height=DEFAULT_HEIGHT):
    values = [float(vx), float(vy), float(vyaw), float(height)]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Run command values must be finite.")
    if not MIN_HEIGHT <= values[3] <= DEFAULT_HEIGHT:
        raise ValueError(f"Height must be within {MIN_HEIGHT}-{DEFAULT_HEIGHT} m.")
    return str([round(v, 4) for v in values])


def message(vx, vy, vyaw, height=DEFAULT_HEIGHT):
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
    return String_(data=encode(vx, vy, vyaw, height))
