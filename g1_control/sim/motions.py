"""Scripted joint poses and gestures for the simulated motion service.

These are visual stand-ins authored for this console, not Unitree's firmware motions. Angles are
radians in G1 29-DoF slot order; anything not listed comes from the base pose. Every target is
clamped to the model's joint limits before use.
"""
from ..connectors.lowlevel import G1Joint as J, NUM_MOTORS

LEGS = range(0, 12)
ARMS = range(15, 29)


def pose(base=None, **joints):
    q = list(base) if base is not None else [0.0] * NUM_MOTORS
    for name, value in joints.items():
        q[getattr(J, name)] = value
    return tuple(q)


def legs(hip, knee, ankle):
    return dict(LeftHipPitch=hip, LeftKnee=knee, LeftAnklePitch=ankle,
                RightHipPitch=hip, RightKnee=knee, RightAnklePitch=ankle)


ARMS_REST = dict(LeftShoulderPitch=0.05, LeftShoulderRoll=0.15, LeftElbow=0.6,
                 RightShoulderPitch=0.05, RightShoulderRoll=-0.15, RightElbow=0.6)

STAND = pose(**legs(-0.1, 0.3, -0.2), **ARMS_REST)
SQUAT = pose(STAND, **legs(-1.35, 2.3, -0.85))
SIT = pose(STAND, **legs(-1.55, 1.55, 0.0))

# Arm poses, written for the right arm. mirror() gives the left arm (roll and yaw change sign).
# Conventions checked with forward kinematics and rendered previews: shoulder pitch < 0 raises the
# arm forward/up; right shoulder roll < 0 lifts it out to the side; elbow 0 is bent 90 degrees with
# the forearm forward and positive values straighten it; with the arm out to the side, right
# shoulder yaw -1.57 points the forearm up.
_MIRROR_SIGN = {"ShoulderPitch": 1, "ShoulderRoll": -1, "ShoulderYaw": -1, "Elbow": 1,
                "WristRoll": -1, "WristPitch": 1, "WristYaw": -1}


def mirror(right):
    return {"Left" + k[5:]: v * _MIRROR_SIGN[k[5:]] for k, v in right.items()}


def both(right):
    return {**right, **mirror(right)}


R_WAVE_UP = dict(RightShoulderPitch=-0.2, RightShoulderRoll=-1.3, RightShoulderYaw=-1.5, RightElbow=0.0)
R_FORWARD = dict(RightShoulderPitch=-0.8, RightShoulderRoll=-0.05, RightElbow=0.6)
R_HAND_UP = dict(RightShoulderPitch=-2.5, RightShoulderRoll=-0.2, RightElbow=0.1)
R_TO_MOUTH = dict(RightShoulderPitch=-1.0, RightShoulderRoll=0.15, RightShoulderYaw=0.6, RightElbow=2.0)
R_KISS_OUT = dict(RightShoulderPitch=-1.2, RightShoulderRoll=-0.4, RightElbow=0.3)
CLAP_OPEN = both(dict(RightShoulderPitch=-1.2, RightShoulderRoll=-0.55, RightElbow=0.5))
CLAP_SHUT = both(dict(RightShoulderPitch=-1.2, RightShoulderRoll=0.1, RightShoulderYaw=0.25, RightElbow=0.6))
HEART = both(dict(RightShoulderPitch=-3.0, RightShoulderRoll=-0.9, RightShoulderYaw=1.57, RightElbow=0.0))
R_HEART = dict(RightShoulderPitch=-1.3, RightShoulderRoll=0.05, RightShoulderYaw=0.6, RightElbow=1.5)
HUG = both(dict(RightShoulderPitch=-1.3, RightShoulderRoll=-0.6, RightShoulderYaw=0.6, RightElbow=0.9))
REJECT = dict(RightShoulderPitch=-1.0, RightShoulderRoll=-0.1, RightShoulderYaw=0.2, RightElbow=1.2,
              RightWristPitch=-0.6)
XRAY = both(dict(RightShoulderPitch=-1.3, RightShoulderRoll=0.2, RightShoulderYaw=0.4, RightElbow=1.6))
FACE_WAVE = dict(RightShoulderPitch=-1.6, RightShoulderRoll=-0.2, RightShoulderYaw=0.3, RightElbow=1.4)
HIGH_WAVE = dict(RightShoulderPitch=-2.8, RightShoulderRoll=-0.4, RightElbow=0.2)
HIGH_FIVE = dict(RightShoulderPitch=-1.9, RightShoulderRoll=-0.3, RightElbow=0.9)
HANDS_UP = both(R_HAND_UP)
L_TO_MOUTH, L_KISS_OUT = mirror(R_TO_MOUTH), mirror(R_KISS_OUT)

# Keyframe sequences: (seconds to reach, arm targets). "hold" keeps the last pose until Release arm.
# Oscillations: (joint, amplitude, frequency Hz, seconds) added around the pose.
GESTURES = {
    # SetTaskId
    "task_0": dict(frames=[(1.0, R_WAVE_UP)], wave=("RightElbow", 0.35, 1.2, 3.0)),
    "task_1": dict(frames=[(1.0, R_WAVE_UP)], wave=("RightElbow", 0.35, 1.2, 3.0), turn=6.283),
    "task_2": dict(frames=[(1.2, R_FORWARD)], hold=True),
    "task_3": dict(frames=[(1.0, R_FORWARD)], wave=("RightElbow", 0.2, 1.5, 2.0)),
    # G1ArmActionClient.ExecuteAction ids from the SDK catalog
    11: dict(frames=[(1.0, {**R_TO_MOUTH, **L_TO_MOUTH}), (0.8, {**R_KISS_OUT, **L_KISS_OUT})]),
    12: dict(frames=[(1.0, L_TO_MOUTH), (0.8, L_KISS_OUT)]),
    13: dict(frames=[(1.0, R_TO_MOUTH), (0.8, R_KISS_OUT)]),
    15: dict(frames=[(1.2, HANDS_UP)], hold=True),
    17: dict(frames=[(0.8, CLAP_OPEN), (0.25, CLAP_SHUT), (0.25, CLAP_OPEN), (0.25, CLAP_SHUT),
                     (0.25, CLAP_OPEN), (0.25, CLAP_SHUT)]),
    18: dict(frames=[(1.0, HIGH_FIVE)], hold=True),
    19: dict(frames=[(1.2, HUG)], hold=True),
    20: dict(frames=[(1.5, HEART)], hold=True),
    21: dict(frames=[(1.2, R_HEART)], hold=True),
    22: dict(frames=[(0.8, REJECT)], wave=("RightShoulderYaw", 0.3, 1.5, 2.0)),
    23: dict(frames=[(1.0, R_HAND_UP)], hold=True),
    24: dict(frames=[(1.2, XRAY)], hold=True),
    25: dict(frames=[(1.0, FACE_WAVE)], wave=("RightShoulderYaw", 0.3, 1.2, 3.0)),
    26: dict(frames=[(1.2, HIGH_WAVE)], wave=("RightShoulderRoll", 0.3, 1.0, 3.0)),
    27: dict(frames=[(1.2, R_FORWARD)], wave=("RightElbow", 0.2, 1.5, 3.0)),
}

ARM_ACTIONS = {99: "release arm", 11: "two-hand kiss", 12: "left kiss", 13: "right kiss", 15: "hands up",
               17: "clap", 18: "high five", 19: "hug", 20: "heart", 21: "right heart", 22: "reject",
               23: "right hand up", 24: "x-ray", 25: "face wave", 26: "high wave", 27: "shake hand"}
