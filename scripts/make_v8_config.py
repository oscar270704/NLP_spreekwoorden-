#!/usr/bin/env python3
"""Write configs/train.v8.yaml: configs/train.yaml with configs/train.v8.patch.yaml applied.

    uv run python scripts/make_v8_config.py [--with-prompt] [--base configs/train.yaml] [--out ...]
    uv run python scripts/make_v8_config.py --patch configs/train.v8.patch.yaml \
        --patch configs/train.v9.patch.yaml --out configs/train.v9.yaml

Patches are applied in order, so v9 keeps the pinned models, retrieval and fit table of v8. A patch
may set `run_name` (replaces it) or `run_name_suffix`, and a `prompt` section (replaces it).

`reward`, `nli`, `lexicon_filter`, `train_data`, `prompt` and `sft` are replaced; `retrieval`, `grpo`,
`lora`, `generation` and `model` are merged key by key, `smoke` one level deeper; `run_name` gets the suffix. With --with-prompt the suggested prompt replaces `prompt`.
Nothing else changes, so model, embedder, lora, generation and smoke keep your values. Comments in
train.yaml are not copied (PyYAML drops them); the patch file documents the changes.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

REPLACED = ("reward", "nli", "fit_judge", "lexicon_filter", "train_data", "prompt", "sft")
MERGED = ("retrieval", "grpo", "lora", "generation", "model")


def _merge(target: dict, patch: dict) -> None:
    """Key by key; a nested mapping (smoke.grpo) is merged too, a value set to null is removed."""
    for key, value in patch.items():
        if value is None:
            target.pop(key, None)
        elif isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def apply_patch(base: dict, patch: dict, *, with_prompt: bool) -> dict:
    result = copy.deepcopy(base)
    if patch.get("run_name"):
        result["run_name"] = patch["run_name"]
    suffix = patch.get("run_name_suffix") or ""
    if suffix and not result["run_name"].endswith(suffix):
        result["run_name"] = result["run_name"] + suffix
    for section in REPLACED:
        if section in patch:
            result[section] = copy.deepcopy(patch[section])
    for section in MERGED:
        if section in patch:
            result.setdefault(section, {}).update(copy.deepcopy(patch[section]))
    if "smoke" in patch:  # merged one level deeper: smoke.grpo, smoke.generation
        _merge(result.setdefault("smoke", {}), patch["smoke"])
    if with_prompt:
        result["prompt"] = copy.deepcopy(patch["prompt_suggestion"])
    return result


def pin_revisions(patch_path: Path, sections=("nli", "fit_judge", "retrieval", "model")) -> list[str]:
    """Write the current Hugging Face commit hash into `revision: null` of each section of the patch
    file, keeping its comments. Returns what was pinned. Pinned revisions are never changed."""
    from huggingface_hub import HfApi

    text = patch_path.read_bytes().decode("utf-8")  # read_text would turn \r\n into \n
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(newline)
    section, model, pinned = None, {}, []
    for line in lines:
        if line and not line.startswith((" ", "#")):
            section = line.split(":")[0]
        elif section in sections and line.strip().startswith(("model:", "name_or_path:")):
            model[section] = line.split(":", 1)[1].split("#")[0].strip()
    section = None
    for i, line in enumerate(lines):
        if line and not line.startswith((" ", "#")):
            section = line.split(":")[0]
        elif section in sections and line.strip().startswith("revision:"):
            value = line.split(":", 1)[1].split("#")[0].strip()
            if value in ("", "null", "~"):
                sha = HfApi().model_info(model[section]).sha
                lines[i] = line.replace("revision: null", f"revision: {sha}", 1)
                pinned.append(f"{section}: {model[section]} @ {sha}")
    patch_path.write_text(newline.join(lines), encoding="utf-8", newline="")
    return pinned


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default=str(REPO / "configs" / "train.yaml"))
    parser.add_argument("--patch", action="append", default=None,
                        help="patch file; repeat to apply several in order (default: train.v8.patch.yaml)")
    parser.add_argument("--out", default=str(REPO / "configs" / "train.v8.yaml"))
    parser.add_argument("--with-prompt", action="store_true", help="also use the suggested prompt")
    parser.add_argument("--pin-revisions", action="store_true", help="write current HF commit hashes into the patch")
    args = parser.parse_args(argv)
    patches = args.patch or [str(REPO / "configs" / "train.v8.patch.yaml")]
    if args.pin_revisions:
        for patch_path in patches:
            for item in pin_revisions(Path(patch_path)):
                print("pinned", item)

    config = yaml.safe_load(Path(args.base).read_text(encoding="utf-8"))
    for patch_path in patches:
        patch = yaml.safe_load(Path(patch_path).read_text(encoding="utf-8"))
        config = apply_patch(config, patch, with_prompt=args.with_prompt and "prompt_suggestion" in patch)

    from spreekwoord.config import validate_train_config

    validate_train_config(config)
    names = " + ".join(Path(p).name for p in [args.base, *patches])
    header = f"# Generated by scripts/make_v8_config.py from {names}.\n"
    Path(args.out).write_text(header + yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(args.out)
    for section, settings in (("nli", config.get("nli")), ("fit_judge", config.get("fit_judge")),
                              ("retrieval.embedder", (config.get("retrieval") or {}).get("embedder"))):
        if settings and not settings.get("revision"):
            print(f"NOTE: {section}.revision is not pinned; real runs refuse until it is (--pin-revisions).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
