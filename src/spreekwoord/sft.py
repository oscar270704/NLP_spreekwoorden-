"""SFT warm-up with LoRA before GRPO (reward mode choice).

The targets are the best choice per train text from the fit table and the place setting
(choice.best_choice), in the short answer format. Nothing comes from dev or test, and nothing is
written by a model: the targets are table look-ups. GRPO then goes on with this adapter
(training.train loads it when the config has an `sft` section).

    sft:
      epochs: 2
      learning_rate: 1.0e-4
      batch_size: 8
      gradient_accumulation_steps: 1
      max_length: 1024
      logging_steps: 10

The adapter goes to <run_dir>/sft-adapter. A second call with the same settings does nothing; with
other settings it refuses, so a GRPO run never silently starts from another warm-up.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SFT_KEYS = frozenset(
    {"epochs", "learning_rate", "batch_size", "gradient_accumulation_steps", "max_length", "logging_steps",
     "warmup", "max_steps", "text_share", "split_seed"}
)


def split_part(rows, config: dict[str, Any], part: str) -> list:
    """The train rows for the SFT warm-up or for GRPO. `sft.text_share` (e.g. 0.5) of the texts, chosen
    by text_id with `sft.split_seed` (default 13), go to SFT and the rest to GRPO. Without text_share
    (or 0) both get every text, as in v10 and v10.1."""
    import random

    if part not in ("sft", "grpo"):
        raise ValueError(f"part must be 'sft' or 'grpo', got {part!r}")
    settings = config.get("sft") or {}
    share = settings.get("text_share")
    if not share:
        return list(rows)
    share = float(share)
    if not 0.0 < share < 1.0:
        raise ValueError("sft.text_share must be between 0 and 1")
    seed = int(settings.get("split_seed", 13))
    to_sft = [random.Random(f"{seed}:sft-split:{r['text_id']}").random() < share for r in rows]
    return [r for r, s in zip(rows, to_sft, strict=True) if s == (part == "sft")]
# What the warm-up depends on; grpo settings can change without making it stale.
SFT_SECTIONS = ("seed", "model", "lora", "sft", "prompt", "reward", "retrieval", "train_data", "lexicon_filter", "fit_judge")


def sft_adapter_dir(config: dict[str, Any]) -> Path:
    from spreekwoord.training import run_dir_for

    return run_dir_for(config) / "sft-adapter"


def sft_hash(config: dict[str, Any]) -> str:
    from spreekwoord.config import config_hash

    return config_hash({k: config.get(k) for k in SFT_SECTIONS})


def run_sft(config: dict[str, Any], *, train_limit: int | None = None) -> Path:
    from peft import LoraConfig
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    from spreekwoord.choice import sft_rows
    from spreekwoord.device import detect_device, precision_settings
    from spreekwoord.runmeta import read_sidecar, run_metadata, write_meta
    from spreekwoord.training import load_model, load_tokenizer, run_dir_for

    if (config.get("reward") or {}).get("mode") != "choice":
        raise ValueError("the SFT warm-up needs reward.mode 'choice': its targets are short answers")
    settings = dict(config.get("sft") or {})
    if not settings:
        raise ValueError("the config has no `sft` section")
    unknown = sorted(set(settings) - SFT_KEYS)
    if unknown:
        raise ValueError(f"sft has unknown keys {unknown}")

    out = sft_adapter_dir(config)
    digest = sft_hash(config)
    if (out / "adapter_config.json").exists():
        previous = read_sidecar(out) or {}
        if previous.get("sft_hash") == digest:
            print(f"SFT-adapter bestaat al met dezelfde instellingen: {out}")
            return out
        raise ValueError(f"{out} was made with other settings; use a new run_name")

    seed = config["seed"]
    set_seed(seed)
    device = detect_device()
    precision = precision_settings(device)
    stats: dict[str, Any] = {}
    rows = sft_rows(config, limit=train_limit, stats=stats)
    if not rows:
        raise ValueError("no SFT rows")

    from datasets import Dataset

    dataset = Dataset.from_list(rows)
    model_cfg = config["model"]
    tokenizer = load_tokenizer(model_cfg["name_or_path"], model_cfg.get("revision"))
    model = load_model(model_cfg["name_or_path"], model_cfg.get("revision"), precision["model_dtype"])
    args = SFTConfig(
        output_dir=str(run_dir_for(config) / "sft-checkpoints"),
        seed=seed,
        data_seed=seed,
        bf16=precision["bf16"],
        fp16=precision["fp16"],
        use_cpu=precision["use_cpu"],
        num_train_epochs=float(settings.get("epochs", 2)),
        max_steps=int(settings.get("max_steps", -1)),
        learning_rate=float(settings.get("learning_rate", 1e-4)),
        warmup_steps=float(settings.get("warmup", 0.05)),  # below 1: a share of the steps
        per_device_train_batch_size=int(settings.get("batch_size", 8)),
        gradient_accumulation_steps=int(settings.get("gradient_accumulation_steps", 1)),
        max_length=int(settings.get("max_length", 1024)),
        logging_steps=int(settings.get("logging_steps", 10)),
        completion_only_loss=True,  # learn the answer, not the prompt
        save_strategy="no",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **config["lora"]),
    )
    trainer.train()
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1, ensure_ascii=False), encoding="utf-8")
    write_meta(out, run_metadata(config, step="sft", sft_hash=digest, device=device.as_dict(), precision=precision,
                                 n_rows=len(rows), train_data=stats))
    losses = [e["loss"] for e in trainer.state.log_history if "loss" in e]
    accuracies = [e["mean_token_accuracy"] for e in trainer.state.log_history if "mean_token_accuracy" in e]
    print(f"SFT-doelen: {stats.get('targets')}")
    if losses:
        print(f"SFT-verlies: eerste {losses[0]:.3f}, laatste {losses[-1]:.3f}"
              + (f"; token-nauwkeurigheid laatste {accuracies[-1]:.1%}" if accuracies else ""))
    return out
