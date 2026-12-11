"""One-time preparation of the WiLoR hand tracker's model files (run with .venv-tracker).

    .venv-tracker\\Scripts\\python.exe -m g1_control.tracking.setup_wilor

Files in models/wilor/:
* detector.pt, wilor_final.ckpt: the authors' release (huggingface.co/spaces/rolpotamias/WiLoR),
  checked against the SHA-256 recorded below before anything is loaded.
* wilor_final.safetensors: written here, the network weights only (fp16). The tracker loads this, so
  no pickle from the checkpoint is ever executed at run time.
* mano_mean_params.npz: from the WiLoR repository.
* MANO_RIGHT.pkl: YOU download it from https://mano.is.tue.mpg.de (free account, non-commercial
  licence). It stores some arrays as `chumpy` objects, an unmaintained library that no longer imports
  with current numpy, so a plain-numpy copy MANO_RIGHT_numpy.pkl is written with a whitelisting
  unpickler.
"""
import hashlib
import pickle
import sys
from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "models" / "wilor"
OFFICIAL_SHA256 = {
    "detector.pt": "5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033",
    "wilor_final.ckpt": "3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2",
}
DOWNLOADS = "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/"


def sha256(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify(name):
    path = MODELS / name
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Download it from {DOWNLOADS}{name}")
    got = sha256(path)
    if got != OFFICIAL_SHA256[name]:
        raise SystemExit(f"{name} does not match the official release (sha256 {got}). Download it again.")
    return path


def convert_checkpoint():
    import torch
    from safetensors.torch import save_file
    source = verify("wilor_final.ckpt")
    target = MODELS / "wilor_final.safetensors"
    try:
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    except Exception:  # Lightning checkpoints also pickle hyper-parameters; the hash check above vouches for it
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    state = {k: v.detach().to(torch.float16).contiguous() if v.is_floating_point() else v.contiguous()
             for k, v in checkpoint["state_dict"].items()
             if isinstance(v, torch.Tensor) and not k.startswith(("discriminator.", "mano."))}
    save_file(state, str(target))
    print(f"Wrote {target.name}: {len(state)} tensors, {target.stat().st_size / 1e6:.0f} MB")


class _Chumpy:
    """Stand-in for chumpy objects: keeps their pickled state ('kind' is the chumpy class name)."""
    kind = "Ch"

    def __init__(self, *args, **kwargs):
        self.state = {}

    def __setstate__(self, state):
        self.state = state if isinstance(state, dict) else {"x": state}


def _chumpy_array(value, key):
    """The array a chumpy object holds: Ch keeps it in 'x'; Select (the official MANO's shapedirs) picks
    flat indices 'idxs' out of another object 'a' and reshapes them to 'preferred_shape'."""
    import numpy as np
    if not isinstance(value, _Chumpy):
        return np.asarray(value)
    state = value.state
    if value.kind == "Select" and "a" in state and "idxs" in state:
        picked = _chumpy_array(state["a"], key).ravel()[np.asarray(state["idxs"], dtype=np.int64)]
        shape = state.get("preferred_shape")
        return picked.reshape(shape) if shape is not None else picked
    if "x" in state:
        return np.asarray(state["x"])
    raise SystemExit(f"MANO entry {key!r} is a chumpy {value.kind} expression without data; cannot convert.")


class _ManoUnpickler(pickle.Unpickler):
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
               ("numpy._core.multiarray", "scalar"), ("scipy.sparse.csc", "csc_matrix"),
               ("scipy.sparse._csc", "csc_matrix"), ("copyreg", "_reconstructor"), ("copy_reg", "_reconstructor"),
               ("builtins", "object"), ("__builtin__", "object"), ("builtins", "set"), ("__builtin__", "set"),
               ("_codecs", "encode")}

    def find_class(self, module, name):
        if module.split(".")[0] == "chumpy":
            return type(f"Chumpy{name}", (_Chumpy,), {"kind": name})
        if (module, name) in self.ALLOWED:
            module = {"copy_reg": "copyreg", "__builtin__": "builtins", "scipy.sparse.csc": "scipy.sparse",
                      "scipy.sparse._csc": "scipy.sparse"}.get(module, module)
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"{module}.{name} is not expected in a MANO model file")


def clean_mano(source, target):
    import numpy as np
    with open(source, "rb") as f:
        data = _ManoUnpickler(f, encoding="latin1").load()
    if not isinstance(data, dict) or "v_template" not in data:
        raise SystemExit(f"{source} does not look like a MANO model.")
    clean = {}
    for key, value in data.items():
        clean[key] = _chumpy_array(value, key) if isinstance(value, _Chumpy) else value
    if data.get("v_template") is not None and np.asarray(clean["v_template"]).shape != (778, 3):
        raise SystemExit("Unexpected MANO template shape; is this MANO_RIGHT.pkl?")
    with open(target, "wb") as f:
        pickle.dump(clean, f, protocol=4)
    print(f"Wrote {Path(target).name} (plain numpy, {len(clean)} entries)")


def main():
    verify("detector.pt")
    if not (MODELS / "mano_mean_params.npz").is_file():
        raise SystemExit("Missing models/wilor/mano_mean_params.npz (from github.com/rolpotamias/WiLoR, mano_data/).")
    if (MODELS / "wilor_final.safetensors").is_file() and "--force" not in sys.argv:
        print("wilor_final.safetensors exists (use --force to rebuild).")
    else:
        convert_checkpoint()
    mano = MODELS / "MANO_RIGHT.pkl"
    if mano.is_file():
        clean_mano(mano, MODELS / "MANO_RIGHT_numpy.pkl")
    else:
        print("MANO_RIGHT.pkl not found. Sign up at https://mano.is.tue.mpg.de, download 'Models & Code', "
              f"unzip and copy mano_v1_2/models/MANO_RIGHT.pkl to {MODELS}, then run this again.")
    print("Done.")


if __name__ == "__main__":
    main()
