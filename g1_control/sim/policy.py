"""Unitree's pre-trained G1 walking policy (unitree_rl_gym), evaluated with numpy.

unitree_rl_gym ships the policy as a TorchScript archive (deploy/pre_train/g1/motion.pt): an LSTM
(47 inputs, 64 hidden) followed by Linear(64, 32), ELU, Linear(32, 12). Its deploy_mujoco.py runs it
with PyTorch. Here the weights are read from the archive with a whitelisting unpickler, so neither
PyTorch (~200 MB) is needed nor can the file run code: only the tensor and module records listed in
_ALLOWED are accepted.

The observation and action conventions are those of deploy_mujoco.py and configs/g1.yaml: 12 leg
joints, 50 Hz, gait period 0.8 s, actions are offsets from DEFAULT_ANGLES scaled by 0.25.
"""
import io
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = PROJECT / "unitree_rl_gym" / "deploy" / "pre_train" / "g1" / "motion.pt"

# deploy/deploy_mujoco/configs/g1.yaml
KP = np.array([100, 100, 100, 150, 40, 40] * 2, float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2, float)
DEFAULT_ANGLES = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2, float)
ANG_VEL_SCALE, DOF_POS_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.25, 1.0, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.25])
MAX_CMD = np.array([0.8, 0.5, 1.57])  # deploy_real/configs/g1.yaml
PERIOD = 0.8
CONTROL_DT = 0.02


class _Record:
    """Stand-in for a TorchScript module object: just keeps its attributes."""

    def __init__(self, *args):
        self.state = {}

    def __setstate__(self, state):
        self.state = dict(state)

    def __getitem__(self, key):
        return self.state[key]


class _Storage:
    pass


def _rebuild_tensor(storage, offset, size, stride, _requires_grad=False, _hooks=None):
    itemsize = storage.itemsize
    view = np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                           strides=tuple(s * itemsize for s in stride))
    return np.array(view, dtype=np.float64)


_ALLOWED = {
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
    ("torch", "FloatStorage"): _Storage,
    ("collections", "OrderedDict"): OrderedDict,
    ("torch.jit._pickle", "build_tensorlist"): list,
    ("torch.jit._pickle", "restore_type_tag"): lambda value, _tag=None: value,
}


class _Unpickler(pickle.Unpickler):
    def __init__(self, data, archive, prefix):
        super().__init__(io.BytesIO(data))
        self.archive, self.prefix = archive, prefix

    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return _ALLOWED[(module, name)]
        if module.startswith("__torch__."):
            return _Record
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a policy file")

    def persistent_load(self, pid):
        kind, storage_type, key, _location, numel = pid
        if kind != "storage" or storage_type is not _Storage or not str(key).isdigit():
            raise pickle.UnpicklingError(f"Unsupported storage record {pid!r}")
        raw = self.archive.read(f"{self.prefix}/data/{key}")
        values = np.frombuffer(raw, dtype="<f4")
        if values.size != numel:
            raise pickle.UnpicklingError(f"Storage {key} has {values.size} values, expected {numel}")
        return values


def load_weights(path=DEFAULT_POLICY):
    """Read the policy archive's module tree without executing code from it."""
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        if len(names) != 1:
            raise ValueError(f"{path} is not a TorchScript archive")
        prefix = names[0][:-len("/data.pkl")]
        if archive.read(f"{prefix}/byteorder").strip() != b"little":
            raise ValueError("Only little-endian policy archives are supported")
        return _Unpickler(archive.read(names[0]), archive, prefix).load()


class WalkingPolicy:
    """The G1 LSTM policy: observation (47) -> leg joint targets (12)."""

    def __init__(self, path=DEFAULT_POLICY):
        root = load_weights(path)
        lstm, actor = root["memory"], root["actor"]
        self.w_ih, self.w_hh = lstm["weight_ih_l0"], lstm["weight_hh_l0"]
        self.b = lstm["bias_ih_l0"] + lstm["bias_hh_l0"]
        self.l1_w, self.l1_b = actor["0"]["weight"], actor["0"]["bias"]
        self.l2_w, self.l2_b = actor["2"]["weight"], actor["2"]["bias"]
        if self.w_ih.shape != (256, 47) or self.l2_w.shape != (12, 32):
            raise ValueError(f"Unexpected policy shapes {self.w_ih.shape} / {self.l2_w.shape}")
        self.reset()

    def reset(self):
        self.h, self.c = np.zeros(64), np.zeros(64)
        self.action = np.zeros(12)
        self.time = 0.0

    def __call__(self, obs):
        gates = self.w_ih @ obs + self.w_hh @ self.h + self.b
        i, f, g, o = np.split(gates, 4)  # PyTorch gate order
        sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))
        self.c = sigmoid(f) * self.c + sigmoid(i) * np.tanh(g)
        self.h = sigmoid(o) * np.tanh(self.c)
        x = self.l1_w @ self.h + self.l1_b
        x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU(alpha=1)
        return self.l2_w @ x + self.l2_b

    def step(self, quat, omega, q, dq, command):
        """One 50 Hz update from the pelvis quaternion (w, x, y, z), body-frame angular velocity,
        leg joint positions/velocities and command (vx, vy, yaw rate). Returns leg targets."""
        w, x, y, z = quat
        gravity = np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])
        self.time += CONTROL_DT
        phase = (self.time % PERIOD) / PERIOD
        obs = np.concatenate([np.asarray(omega) * ANG_VEL_SCALE, gravity,
                              np.clip(command, -MAX_CMD, MAX_CMD) * CMD_SCALE,
                              (np.asarray(q) - DEFAULT_ANGLES) * DOF_POS_SCALE,
                              np.asarray(dq) * DOF_VEL_SCALE, self.action,
                              [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]])
        self.action = self(obs)
        return self.action * ACTION_SCALE + DEFAULT_ANGLES
