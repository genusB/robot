"""The simulated G1 with two Inspire RH56DFTP hands and objects, in one MuJoCo model.

Used by `python -m g1_control.sim.mujoco_g1 --hands`. Starts from unitree_mujoco's G1 29-DoF scene
and replaces each rubber hand with the xr_teleoperate Inspire hand (same model as the stand-alone
hand simulator, inspire_hand.py).

Mount: the xr_teleoperate hand was fitted onto Unitree's G1 + Inspire FTP model (unitree_ros,
g1_description/inspire_hand/FTP_*_hand.urdf) by matching the eight finger joints of both hands:
1-4 mm apart. MOUNT is that fit in the wrist yaw link's frame, rounded to the axis-aligned rotation.
The palm is made heavier so that each hand weighs HAND_MASS. Unitree's FTP model lists 0.878 kg;
with that the simulator's own Lock Stand (a fixed posture, not Unitree's firmware) tips forward
once the band is lowered: the centre of mass moves ahead of the feet and the ankles saturate
(0.55 kg still stands, 0.65 kg does not). Until that stand controller balances heavier arm loads,
the hands weigh 0.5 kg here.

The robot keeps its 29 motors (nu = 29) and its sensors, so Unitree's DDS bridge, the motion
service and the walking policy work unchanged. The hands' motors are emulated by HandEmulator as
joint torques, each hand behind its own Modbus TCP server (right 6000, left 6001 by default).
"""
import warnings

from . import inspire_hand as IH
from . import objects

SIDES = ("left", "right")
MOUNT = {  # side: (position in the wrist yaw link, quaternion w x y z)
    "right": ([0.0613, -0.0029, 0.005], [0.0, 0.70711, -0.70711, 0.0]),
    "left": ([0.0613, 0.0031, 0.005], [0.70711, 0.0, 0.0, 0.70711]),
}
HAND_MASS = 0.5    # kg per hand (Unitree's G1 + Inspire FTP URDF: 0.878 kg; see above)
NOSLIP_ITERATIONS = 5


def arms_rest():
    """Arm pose for standing and walking with the hands. Unitree's walking policy was trained without
    arm joints; it walks as commanded when the upper body's centre of mass sits where the training
    model had it (17.7 mm ahead of the pelvis for the stock G1 in motions.ARMS_REST). The heavier
    hands move it to 31 mm with that pose, and the policy then walks up to twice as fast as asked.
    Shoulders 0.30 rad back with elbows at 0.25 rad bring it back to 17.5 mm."""
    import numpy as np
    from . import motions as M
    rest = np.array(M.STAND, dtype=float)[15:29]
    rest[[M.J.LeftShoulderPitch - 15, M.J.RightShoulderPitch - 15]] = 0.30
    rest[[M.J.LeftElbow - 15, M.J.RightElbow - 15]] = 0.25
    return rest
HAND_PORTS = {"right": 6000, "left": 6001}   # Modbus TCP on 127.0.0.1; the real hands both use 6000


def build(scene_path, assets=IH.ASSETS, with_objects=True):
    """Compile the G1 scene with both hands (and objects). Returns (model, {side: driver joints})."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(scene_path))
    drivers = {}
    for side in SIDES:
        p = side[0].upper()
        wrist = spec.body(f"{side}_wrist_yaw_link")
        for geom in list(wrist.geoms):
            if geom.meshname == f"{side}_rubber_hand":
                spec.delete(geom)
        hand, drivers[side] = IH.load_hand_spec(side, assets)
        palm = hand.body(f"{p}_hand_base_link")
        total = sum(body.mass for body in hand.bodies)
        scale = (palm.mass + HAND_MASS - total) / palm.mass
        palm.mass *= scale
        palm.fullinertia = [v * scale for v in palm.fullinertia]
        pos, quat = MOUNT[side]
        frame = wrist.add_frame(pos=pos, quat=quat)
        with warnings.catch_warnings():  # names stay unique without a prefix: hand names start with L_ / R_
            warnings.simplefilter("ignore")
            frame.attach_body(palm, "", "")   # also brings the hand's mimic-joint equalities
    if with_objects:
        objects.add_to_spec(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = spec.compile()
    for side in SIDES:
        IH.set_hand_dynamics(model, side)
    # MuJoCo's soft contacts let a held object creep out of a grip (about 1 cm/s for the handle);
    # the no-slip pass removes that. Measured cost: see docs/robot-hands.md.
    model.opt.noslip_iterations = NOSLIP_ITERATIONS
    return model, drivers
