"""Generate rewrites for a split with the base model or a trained adapter.

Writes <run_dir>/generations-<tag>/<split>.jsonl, appending batch by batch, so a stopped session
resumes where it left off. The test split needs final=True: it is for the final report only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from spreekwoord.config import config_hash


def _adapter_fingerprint(adapter: Path | None) -> str | None:
    """Hash of the adapter weights, so a retrained adapter cannot extend old generations."""
    if adapter is None:
        return None
    weights = Path(adapter) / "adapter_model.safetensors"
    return hashlib.sha256(weights.read_bytes()).hexdigest()[:16] if weights.exists() else None


def _done_ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            ids.append(json.loads(line)["text_id"])
        except (json.JSONDecodeError, KeyError):
            break  # a line cut off by a disconnect; it and anything after are regenerated
    return ids


def _truncate_to(path: Path, n_lines: int) -> None:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)[:n_lines]
    path.write_text("".join(lines), encoding="utf-8")


def generate(
    config: dict[str, Any],
    split: str,
    *,
    adapter: Path | None,
    final: bool = False,
    limit: int | None = None,
) -> Path:
    if split == "test" and not final:
        raise PermissionError("generating on the test split needs final=True (--final); tune on dev")

    import torch
    from transformers import set_seed

    from spreekwoord.data import read_split
    from spreekwoord.device import detect_device, precision_settings
    from spreekwoord.examples import build_examples, candidate_options
    from spreekwoord.lexicon_filter import display_form
    from spreekwoord.retrieval import build_retriever
    from spreekwoord.runmeta import read_sidecar, run_metadata, write_meta
    from spreekwoord.training import load_model, load_tokenizer, run_dir_for

    tag = "base" if adapter is None else Path(adapter).name
    output = run_dir_for(config) / f"generations-{tag}" / f"{split}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = config_hash({**config, "_adapter": _adapter_fingerprint(adapter)})

    previous = read_sidecar(output)
    if previous is not None and previous.get("config_hash") != digest and output.exists():
        raise ValueError(f"{output} was made with another config or adapter; move it away or use a new run_name")

    rows = read_split(split)
    if limit is not None:
        rows = rows[:limit]
    done = _done_ids(output)
    if output.exists():
        _truncate_to(output, len(done))
    done_set = set(done)
    todo = [r for r in rows if r["text_id"] not in done_set]

    set_seed(config["seed"])
    device = detect_device()
    precision = precision_settings(device)
    meta = run_metadata(
        config,
        step="generate",
        config_hash=digest,
        split=split,
        final=final,
        model=config["model"],
        adapter=None if adapter is None else str(adapter),
        device=device.as_dict(),
        n_rows=len(rows),
        resumed_after=len(done),
    )

    write_meta(output, meta)  # before generating, so a disconnect cannot hide which config was used

    if todo:
        retriever = build_retriever(config)
        # No candidate cap here: it only spreads proverbs over the train split (training.build_dataset).
        examples = build_examples(todo, retriever, config["prompt"], **candidate_options(config, split))
        choice_settings = None
        if (config.get("reward") or {}).get("mode") == "choice":
            from spreekwoord.choice import ChoiceSettings

            choice_settings = ChoiceSettings.from_config(config["reward"])
        model_cfg = config["model"]
        tokenizer = load_tokenizer(model_cfg["name_or_path"], model_cfg.get("revision"))
        # Generation uses bf16 where supported, float16 on other CUDA GPUs, float32 elsewhere.
        dtype = {"cuda": "bfloat16" if device.bf16 else "float16"}.get(device.type, precision["model_dtype"])
        model = load_model(model_cfg["name_or_path"], model_cfg.get("revision"), dtype)
        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter))
        model.to(device.type).eval()
        meta["generation_dtype"] = dtype

        settings = config["generation"]
        batch_size = int(settings["batch_size"])
        with output.open("a", encoding="utf-8") as handle:
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                texts = [
                    tokenizer.apply_chat_template(e["prompt"], add_generation_prompt=True, tokenize=False)
                    for e in batch
                ]
                encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
                encoded = {k: v.to(device.type) for k, v in encoded.items()}
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded,
                        max_new_tokens=int(settings["max_new_tokens"]),
                        do_sample=bool(settings["do_sample"]),
                        pad_token_id=tokenizer.pad_token_id,
                    )
                new_tokens = generated[:, encoded["input_ids"].shape[1] :]
                completions = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for example, completion in zip(batch, completions, strict=True):
                    record = {k: example[k] for k in ("text_id", "source_text", "candidate_ids", "source_proverb_ids")}
                    # The candidates by name as well, so the file can be read without the lexicon.
                    record["candidates"] = [
                        {"proverb_id": pid, "form": display_form(retriever.entry(pid)["canonical_form"])}
                        for pid in example["candidate_ids"]
                    ]
                    if choice_settings is None:
                        record["completion"] = completion.strip()
                    else:
                        # The model's short answer, and the text it stands for (the source with the
                        # proverb at its place; the source itself for "geen" or an unreadable answer).
                        from spreekwoord.choice import render_answer

                        forms = {c["proverb_id"]: c["form"] for c in record["candidates"]}
                        record["answer"] = completion.strip()
                        record["completion"] = render_answer(
                            record["answer"], example["source_text"], example["candidate_ids"], forms, choice_settings
                        )
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()

    write_meta(output, meta)
    return output
