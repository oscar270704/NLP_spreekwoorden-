"""Load and check configs/train.yaml (retrieval, reward, training and generation settings)."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from spreekwoord.paths import REPO_ROOT

DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "train.yaml"
SECTIONS = ("seed", "run_name", "model", "embedder", "retrieval", "prompt", "reward", "lora", "grpo", "generation")
# Set by the code, from the seed, the detected device, load_paths() and reward.weights.
RESERVED_GRPO_KEYS = frozenset({"seed", "data_seed", "bf16", "fp16", "use_cpu", "output_dir", "reward_weights"})


def _grpo_fields() -> set[str]:
    import dataclasses

    from trl import GRPOConfig

    return {f.name for f in dataclasses.fields(GRPOConfig)}


def validate_train_config(config: dict[str, Any], *, check_grpo_fields: bool = True) -> None:
    if not isinstance(config, dict):
        raise ValueError("train config: expected a mapping")
    missing = [s for s in SECTIONS if s not in config]
    if missing:
        raise ValueError(f"train config: missing sections {missing}")
    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool):
        raise ValueError("train config: seed must be an integer")
    if not isinstance(config["run_name"], str) or not config["run_name"].strip():
        raise ValueError("train config: run_name must be a non-empty string")
    if "/" in config["run_name"] or "\\" in config["run_name"]:
        raise ValueError("train config: run_name must not contain path separators")
    grpo = config["grpo"]
    reserved = sorted(RESERVED_GRPO_KEYS & grpo.keys())
    if reserved:
        raise ValueError(f"train config: grpo must not set {reserved}; they are set by the code")
    if check_grpo_fields:
        unknown = sorted(set(grpo) - _grpo_fields())
        if unknown:
            raise ValueError(f"train config: grpo has keys that trl.GRPOConfig lacks: {unknown}")
    for key in ("system", "user"):
        if not isinstance(config["prompt"].get(key), str):
            raise ValueError(f"train config: prompt.{key} must be a string")


def load_train_config(path: str | Path | None = None) -> dict[str, Any]:
    source = Path(path or DEFAULT_TRAIN_CONFIG)
    with source.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_train_config(config)
    return config


def apply_smoke(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with the `smoke` overrides applied and `-smoke` added to the run name."""
    smoke = config.get("smoke") or {}
    result = copy.deepcopy(config)
    result["run_name"] = f"{config['run_name']}-smoke"
    for section in ("grpo", "generation", "sft"):
        if section in result and smoke.get(section):
            result[section].update(smoke[section])
    validate_train_config(result)
    return result


def config_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
