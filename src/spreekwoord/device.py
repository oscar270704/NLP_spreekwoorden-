"""Detect the accelerator at run time. Nothing assumes CUDA or a specific GPU."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DeviceInfo:
    type: str  # "cuda", "mps" or "cpu"
    name: str
    bf16: bool  # whether bf16 mixed precision is supported
    memory_gb: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def detect_device() -> DeviceInfo:
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return DeviceInfo(
            type="cuda",
            name=torch.cuda.get_device_name(0),
            bf16=bool(torch.cuda.is_bf16_supported()),
            memory_gb=round(props.total_memory / 1024**3, 1),
        )
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return DeviceInfo(type="mps", name="mps", bf16=False)
    return DeviceInfo(type="cpu", name="cpu", bf16=False)


def precision_settings(device: DeviceInfo) -> dict:
    """Mixed-precision flags for GRPOConfig, and the dtype to load the model in.

    trl defaults to bf16=True when fp16 is unset, which fails on GPUs without bf16 (such as a T4),
    so both flags are always set explicitly. Without bf16, weights stay float32 and fp16 autocast
    is used on CUDA; mps and cpu train in float32.
    """
    if device.type == "cuda" and device.bf16:
        return {"bf16": True, "fp16": False, "use_cpu": False, "model_dtype": "bfloat16"}
    if device.type == "cuda":
        return {"bf16": False, "fp16": True, "use_cpu": False, "model_dtype": "float32"}
    return {"bf16": False, "fp16": False, "use_cpu": device.type == "cpu", "model_dtype": "float32"}
