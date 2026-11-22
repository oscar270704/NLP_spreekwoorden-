"""GRPO training with trl 1.17.1 and a LoRA adapter.

Built for sessions that can stop at any time (Colab): checkpoints go to
<outputs_dir>/runs/<run_name>/checkpoints, and a new session with the same config resumes from the
last one. Each session is recorded in run_meta.yaml with its device and the step it reached.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import yaml

from spreekwoord.config import config_hash
from spreekwoord.paths import load_paths

DATASET_COLUMNS = ("prompt", "text_id", "source_text", "candidate_ids", "source_proverb_ids")


def run_dir_for(config: dict[str, Any]) -> Path:
    return load_paths()["outputs_dir"] / "runs" / config["run_name"]


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _features():
    from datasets import Features, List, Value

    return Features(
        {
            "prompt": List({"role": Value("string"), "content": Value("string")}),
            "text_id": Value("string"),
            "source_text": Value("string"),
            "candidate_ids": List(Value("string")),
            "source_proverb_ids": List(Value("string")),
        }
    )


TRAIN_DATA_KEYS = frozenset({"drop_meta", "drop_without_candidates"})


def train_data_settings(config: dict[str, Any]) -> dict[str, bool]:
    """`train_data` in configs/train.yaml; both filters are off when the section is absent."""
    section = dict(config.get("train_data") or {})
    unknown = sorted(set(section) - TRAIN_DATA_KEYS)
    if unknown:
        raise ValueError(f"train_data has unknown keys {unknown}")
    return {key: bool(section.get(key, False)) for key in sorted(TRAIN_DATA_KEYS)}


def build_dataset(
    config: dict[str, Any], split: str, limit: int | None = None, stats: dict | None = None, part: str | None = None
):
    """The prompt dataset. For the train split only, `train_data` can drop texts that are model
    commentary ("Ik ben een AI ...") or that have no candidate left after reranking, so the policy
    never learns to force an unfitting proverb into a text. Counts go into `stats`.

    part ("sft" or "grpo", train split only): with `sft.text_share`, the SFT warm-up and GRPO get
    disjoint train texts, so GRPO does not start on texts the warm-up has already learned by heart."""
    from datasets import Dataset

    from spreekwoord.data import read_split
    from spreekwoord.examples import build_examples, candidate_options
    from spreekwoord.retrieval import build_retriever
    from spreekwoord.textgen import meta_reason

    rows = read_split(split)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"the {split} split is empty")
    counts_part = {}
    if part is not None and split == "train":
        from spreekwoord.sft import split_part

        before = len(rows)
        rows = split_part(rows, config, part)
        counts_part = {"part": part, "rows_other_part": before - len(rows)}
    filters = train_data_settings(config) if split == "train" else {k: False for k in TRAIN_DATA_KEYS}
    counts = {"rows": len(rows), "dropped_meta": 0, "dropped_without_candidates": 0, **counts_part}
    if filters["drop_meta"]:
        kept = [r for r in rows if meta_reason(r["text"]) is None]
        counts["dropped_meta"] = len(rows) - len(kept)
        rows = kept
    share = config["retrieval"].get("max_candidate_share") if split == "train" else None
    examples = build_examples(
        rows, build_retriever(config), config["prompt"], max_share=share, stats=counts, **candidate_options(config, split)
    )
    if filters["drop_without_candidates"]:
        kept_examples = [e for e in examples if e["candidate_ids"]]
        counts["dropped_without_candidates"] = len(examples) - len(kept_examples)
        examples = kept_examples
    counts["kept"] = len(examples)
    if stats is not None:
        stats.update(counts)
    if not examples:
        raise ValueError(f"no {split} texts left after the train_data filters: {counts}")
    return Dataset.from_list(examples, features=_features())


def load_tokenizer(name_or_path: str, revision: str | None = None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name_or_path, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(name_or_path: str, revision: str | None, dtype_name: str):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        name_or_path, revision=revision, dtype=getattr(torch, dtype_name)
    )


def last_complete_checkpoint(folder: Path) -> str | None:
    """The newest checkpoint that finished saving. The Trainer writes trainer_state.json last, while
    get_last_checkpoint would also pick a folder cut off by a disconnect."""
    found = [
        (int(path.name.removeprefix("checkpoint-")), path)
        for path in folder.glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit() and (path / "trainer_state.json").is_file()
    ]
    return str(max(found)[1]) if found else None


def _load_meta(path: Path) -> dict[str, Any] | None:
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None


def _save_meta(path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tmp.replace(path)  # atomic, so a disconnect never leaves a half-written file


def train(
    config: dict[str, Any], *, train_limit: int | None = None, allow_config_change: bool = False
) -> Path:
    from peft import LoraConfig
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    from spreekwoord.device import detect_device, precision_settings
    from spreekwoord.reward import build_resources, make_reward_funcs
    from spreekwoord.runmeta import git_state, run_metadata

    run_dir = run_dir_for(config)
    meta_path = run_dir / "run_meta.yaml"
    checkpoints = run_dir / "checkpoints"
    digest = config_hash(config)

    meta = _load_meta(meta_path)
    if meta is not None and meta.get("config_hash") != digest:
        if not allow_config_change:
            raise ValueError(
                f"{run_dir} was started with a different config (hash {meta.get('config_hash')}, now "
                f"{digest}). Use a new run_name, or pass --allow-config-change to resume anyway."
            )
        meta.setdefault("config_changes", []).append(
            {"at": _now(), "from_hash": meta.get("config_hash"), "to_hash": digest, "previous_config": meta["config"]}
        )
        meta["config"], meta["config_hash"] = config, digest
    if meta is None:
        meta = run_metadata(
            config,
            step="train",
            config_hash=digest,
            sessions=[],
        )

    seed = config["seed"]
    set_seed(seed)
    device = detect_device()
    precision = precision_settings(device)

    data_stats: dict[str, int] = {}
    dataset = build_dataset(config, "train", limit=train_limit, stats=data_stats,
                            part="grpo" if config.get("sft") else None)
    model_cfg = config["model"]
    tokenizer = load_tokenizer(model_cfg["name_or_path"], model_cfg.get("revision"))
    model = load_model(model_cfg["name_or_path"], model_cfg.get("revision"), precision["model_dtype"])
    peft_config = LoraConfig(task_type="CAUSAL_LM", **config["lora"])
    sft_adapter = None
    if config.get("sft"):
        # GRPO goes on with the adapter of the SFT warm-up (run.py sft) instead of a new one.
        from peft import PeftModel

        from spreekwoord.sft import sft_adapter_dir

        sft_adapter = sft_adapter_dir(config)
        if not (sft_adapter / "adapter_config.json").exists():
            raise SystemExit(f"no SFT adapter at {sft_adapter}; run `run.py sft` first (config has an sft section)")
        model = PeftModel.from_pretrained(model, str(sft_adapter), is_trainable=True)
        peft_config = None
    resources = build_resources(config)
    reward_funcs, reward_weights = make_reward_funcs(
        config["reward"],
        paraphrases=resources.paraphrases,
        embedder=resources.embedder,
        nli=resources.nli,
        ignored_ids=resources.ignored_ids,
        fit_table=resources.fit_table,
        place_table=resources.place_table,
    )

    args = GRPOConfig(
        output_dir=str(checkpoints),
        seed=seed,
        data_seed=seed,
        bf16=precision["bf16"],
        fp16=precision["fp16"],
        use_cpu=precision["use_cpu"],
        reward_weights=reward_weights,
        **config["grpo"],
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    last = last_complete_checkpoint(checkpoints)
    session = {
        "started": _now(),
        "git": git_state(),  # a resumed session may run on another commit than the first one
        "device": device.as_dict(),
        "precision": precision,
        "resumed_from": last,
        "sft_adapter": None if sft_adapter is None else str(sft_adapter),
        "train_rows": len(dataset),
        "train_data": data_stats,
        "status": "running",
    }
    meta["sessions"].append(session)
    _save_meta(meta_path, meta)  # recorded before training, so a disconnect still leaves a trace

    trainer.train(resume_from_checkpoint=last)

    adapter_dir = run_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (run_dir / "log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    session.update({"ended": _now(), "global_step": trainer.state.global_step, "status": "completed"})
    _save_meta(meta_path, meta)
    return run_dir
