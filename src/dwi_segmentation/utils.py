"""Reproducibility, geometry restoration and checkpoint file helpers."""

import hashlib
import json
import os
import platform
import random
import sys
import tempfile
import time
from importlib.metadata import version
from numbers import Integral
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


def seed_everything(seed):
    """Seed random generators; deterministic accelerator kernels are separate."""
    if not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32).")
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(preferred="xpu"):
    """Fail if an explicitly requested accelerator is unavailable."""
    if preferred not in ("auto", "cpu", "xpu", "cuda"):
        raise ValueError("Expected auto, cpu, xpu or cuda.")
    if preferred == "cpu":
        return torch.device("cpu")
    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
    if preferred in ("xpu", "auto") and xpu_available:
        return torch.device("xpu:0")
    if preferred == "xpu":
        raise RuntimeError("Requested XPU is unavailable; review the PyTorch environment and driver.")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if preferred == "cuda":
        raise RuntimeError("Requested CUDA is unavailable.")
    return torch.device("cpu")


def synchronize_device(device):
    """Wait for queued accelerator work before reporting elapsed time."""
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _integer_tuple(values, length):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    values = tuple(values)
    if len(values) != length or any(not isinstance(v, Integral) or isinstance(v, bool) for v in values):
        raise ValueError("Invalid integer geometry metadata.")
    return tuple(map(int, values))


def unpad_prediction(prediction, padding, source_hw):
    """Crop the last two axes back to source size without interpolation."""
    if prediction.ndim not in (2, 3, 4):
        raise ValueError("Expected a 2D mask, [C, H, W] or [B, C, H, W].")
    left, right, top, bottom = _integer_tuple(padding, 4)
    height, width = _integer_tuple(source_hw, 2)
    if min(left, right, top, bottom) < 0 or min(height, width) <= 0:
        raise ValueError("Padding must be non-negative and source size must be positive.")
    if prediction.shape[-2:] != (top + height + bottom, left + width + right):
        raise ValueError("Prediction shape does not match the recorded padding/source size.")
    return prediction[..., top:top+height, left:left+width]


def restore_native_prediction(ras_volume, inverse_transform, native_shape):
    """Restore source array axes without changing voxel values or interpolating."""
    if ras_volume.ndim != 3:
        raise ValueError("Expected a 3D RAS volume.")
    restored = nib.orientations.apply_orientation(ras_volume, inverse_transform)
    if restored.shape != tuple(native_shape):
        raise ValueError("Inverse orientation did not restore the recorded source shape.")
    return np.ascontiguousarray(restored)


def _atomic_write(path, writer):
    """Write to a unique neighboring file, then replace with bounded retries."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    assert temporary.parent.resolve() == path.parent
    writer(temporary)
    for attempt in range(7):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as exc:
            if attempt == 6:
                raise PermissionError(f"Cannot replace {path}; completed temporary file remains at {temporary}.") from exc
            time.sleep(min(0.1 * 2**attempt, 1.0))


def write_json(path, payload):
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    _atomic_write(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def _cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


def capture_rng_state():
    """Use tensors and primitive values compatible with weights_only loading."""
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "numpy": {"name": numpy_state[0], "keys": torch.tensor(numpy_state[1].astype(np.int64)),
                  "position": int(numpy_state[2]), "has_gauss": int(numpy_state[3]),
                  "cached_gaussian": float(numpy_state[4])},
    }
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        state["xpu"] = torch.xpu.get_rng_state_all()
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return _cpu_state(state)


def restore_rng_state(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state["name"], numpy_state["keys"].cpu().numpy().astype(np.uint32),
                         numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
    if "xpu" in state and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.set_rng_state_all([item.cpu() for item in state["xpu"]])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def save_checkpoint(path, model, optimizer, progress):
    """Save weights, optimizer, epoch history and random generator states."""
    payload = dict(progress)
    payload.update({"format_version": 1, "model_state": _cpu_state(model.state_dict()),
                    "optimizer_state": _cpu_state(optimizer.state_dict()), "rng_state": capture_rng_state()})
    _atomic_write(path, lambda temporary: torch.save(payload, temporary))


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unknown checkpoint format.")
    return payload


def file_hashes(paths):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def environment_snapshot(device):
    return {
        "python_executable": sys.executable, "python_version": platform.python_version(),
        "platform": platform.platform(), "selected_device": str(device),
        "packages": {name: version(name) for name in ("torch", "numpy", "nibabel")},
    }


class TrainingCallbacks:
    """Validation-end LR scheduling and early stopping, with resumable state.

    The trainer owns checkpoint/history writes. Call this hook once per completed
    validation, then save its state together with the resulting optimizer state.
    """
    def __init__(self, optimizer, scheduler_config=None, early_stopping_config=None):
        self.scheduler_config = scheduler_config
        self.early_stopping_config = early_stopping_config
        self.scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", **scheduler_config
        ) if scheduler_config is not None else None)
        self.last_epoch = 0
        self.best = None
        self.bad_epochs = 0
        self.stopped = False

    def on_validation_end(self, epoch, mean_patient_iou):
        import math
        if epoch != self.last_epoch + 1:
            raise ValueError("Validation callbacks must run once, in consecutive epoch order.")
        if not math.isfinite(mean_patient_iou) or not 0 <= mean_patient_iou <= 1:
            raise ValueError("Validation IoU must be finite and between zero and one.")
        if self.stopped:
            raise ValueError("This run has already reached its early-stopping condition.")
        if self.scheduler is not None:
            self.scheduler.step(mean_patient_iou)
        if self.early_stopping_config is not None:
            delta = self.early_stopping_config["min_delta"]
            if self.best is None or mean_patient_iou > self.best + delta:
                self.best, self.bad_epochs = float(mean_patient_iou), 0
            else:
                self.bad_epochs += 1
            self.stopped = self.bad_epochs >= self.early_stopping_config["patience"]
        self.last_epoch = epoch
        return self.stopped

    def state_dict(self):
        return {"version": 1, "last_epoch": self.last_epoch, "best": self.best,
                "bad_epochs": self.bad_epochs, "stopped": self.stopped,
                "scheduler": None if self.scheduler is None else self.scheduler.state_dict()}

    def load_state_dict(self, state, completed_epoch):
        if state.get("version") != 1 or state["last_epoch"] != completed_epoch:
            raise ValueError("Callback state is inconsistent with completed validation history.")
        if (self.scheduler is None) != (state["scheduler"] is None):
            raise ValueError("Checkpoint scheduler differs from the requested scheduler.")
        self.last_epoch, self.best = state["last_epoch"], state["best"]
        self.bad_epochs, self.stopped = state["bad_epochs"], state["stopped"]
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
