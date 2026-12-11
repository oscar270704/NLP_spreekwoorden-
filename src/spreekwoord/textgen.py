"""Generate the Dutch input texts (split files) automatically with a small LLM.

Accepted texts are appended to <outputs_dir>/generated_texts/<split>.jsonl, so a stopped Colab session
resumes. A finished real run copies them to the split files; it refuses to replace existing split
files unless overwrite is set, because replacing test texts would silently change the experiment.
"""
from __future__ import annotations

import copy
import json
import random
import re
import shutil
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from spreekwoord.paths import REPO_ROOT, load_paths
from spreekwoord.schema import validate_split_row

DEFAULT_TEXTGEN_CONFIG = REPO_ROOT / "configs" / "generate_texts.yaml"
SPLITS = ("train", "dev", "test")
_WORD = re.compile(r"\w+")
_PLACEHOLDER = re.compile(r"\[[^\]]*\]|<[^>]*>")  # "[Naam vriend]" and the like
_SENTENCE_END = re.compile(r"[.!?…]+(?=\s|$)")
_META_START = re.compile(
    r"^(hier is|hieronder|natuurlijk|zeker|tekst:|titel:|onderwerp:|beste lezer)", re.IGNORECASE
)
# Commentary by the generator anywhere in the text. dev-00005, dev-00030 ("Ik ben een AI en kan geen ...")
# and dev-00067 ("De eerste zin beschrijft de setting") passed the start-only check above.
_META_ANYWHERE = re.compile(
    r"\b((ik ben|ben ik) een (ai|taalmodel|chatbot|ai-assistent|virtuele assistent)\b|"
    r"als (een )?(ai|taalmodel)\b|ik kan geen persoonlijke (ervaringen|gevoelens)|"
    r"de (eerste|tweede|laatste) zin (beschrijft|is)\b|dit (dagboek)?fragment (beschrijft|gaat over))",
    re.IGNORECASE,
)
_DUTCH = {"de", "het", "een", "en", "ik", "is", "dat", "niet", "van", "op", "te", "maar", "met", "ook", "voor"}
_ENGLISH = {"the", "a", "and", "i", "is", "that", "not", "of", "on", "to", "but", "with", "also", "for"}

Generator = Callable[[Sequence[str]], list[str]]


def load_textgen_config(path: str | Path | None = None) -> dict[str, Any]:
    with Path(path or DEFAULT_TEXTGEN_CONFIG).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    topics = config["topics"]
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        shared = set(topics[left]) & set(topics[right])
        if shared:
            raise ValueError(f"topics shared by {left} and {right}: {sorted(shared)}")
    return config


def apply_textgen_smoke(config: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(config))
    smoke = config.get("smoke") or {}
    result["counts"] = {**config["counts"], **smoke.get("counts", {})}
    result["generation"] = {**config["generation"], **smoke.get("generation", {})}
    return result


def clean_text(raw: str) -> str:
    text = " ".join(raw.split())
    return text.strip("\"'“”‘’ ")


def trim_to_last_sentence(text: str) -> str:
    """Drop an unfinished last sentence, as generation stops at a token limit. Unchanged if none ends."""
    ends = list(_SENTENCE_END.finditer(text))
    return text[: ends[-1].end()].strip() if ends else text


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def meta_reason(text: str) -> str | None:
    """'meta_text' when the text is commentary by the generator rather than a text to rewrite."""
    if _META_START.match(text) or _META_ANYWHERE.search(text):
        return "meta_text"
    return None


def rejection_reason(text: str, filters: Mapping[str, Any]) -> str | None:
    """Why a generated text cannot be used, or None. Near-duplicates are checked separately."""
    words = _words(text)
    if not filters["min_words"] <= len(words) <= filters["max_words"]:
        return "length"
    if text[-1] not in ".!?…":
        return "cut_off"
    if meta_reason(text):
        return "meta_text"
    if _PLACEHOLDER.search(text):
        return "placeholder"
    counts = Counter(words)
    if sum(counts[w] for w in _ENGLISH - _DUTCH) > sum(counts[w] for w in _DUTCH - _ENGLISH):
        return "not_dutch"
    return None


def is_near_duplicate(words: set[str], accepted: Sequence[set[str]], threshold: float) -> bool:
    return any(len(words & other) / len(words | other) >= threshold for other in accepted)


def _read_rows(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # a line cut off by a disconnect; it is generated again
    return rows


def _build_prompt(config: Mapping[str, Any], split: str, rng: random.Random) -> tuple[str, str, str]:
    persona_id = rng.choice(sorted(config["personas"]))
    topic = rng.choice(config["topics"][split])
    prompt = config["prompt"].format(
        style=rng.choice(config["styles"]),
        sentences=rng.choice(config["sentences"]),
        persona=config["personas"][persona_id],
        topic=topic,
    )
    return prompt, persona_id, topic


def load_generator(config: Mapping[str, Any]) -> Generator:
    """Sampling with the configured model, on whatever device is available."""
    import torch

    from spreekwoord.device import detect_device
    from spreekwoord.training import load_model, load_tokenizer

    device = detect_device()
    dtype = {"cuda": "bfloat16" if device.bf16 else "float16"}.get(device.type, "float32")
    model_settings = config["model"]
    tokenizer = load_tokenizer(model_settings["name_or_path"], model_settings.get("revision"))
    model = load_model(model_settings["name_or_path"], model_settings.get("revision"), dtype)
    model.to(device.type).eval()
    settings = config["generation"]

    def generate(prompts: Sequence[str]) -> list[str]:
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
            )
            for prompt in prompts
        ]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        encoded = {key: value.to(device.type) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                max_new_tokens=int(settings["max_new_tokens"]),
                do_sample=True,
                temperature=float(settings["temperature"]),
                top_p=float(settings["top_p"]),
                pad_token_id=tokenizer.pad_token_id,
            )
        return tokenizer.batch_decode(output[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)

    return generate


def _source_proverb_filter(enabled: bool) -> Callable[[str], bool]:
    if not enabled:
        return lambda text: False
    from spreekwoord import matching

    return lambda text: bool(matching.find_proverbs(text))


def generate_texts(
    config: Mapping[str, Any],
    *,
    smoke: bool = False,
    overwrite: bool = False,
    filter_proverbs: bool = True,
    generator: Generator | None = None,
) -> Path:
    from spreekwoord import matching
    from spreekwoord.runmeta import run_metadata

    paths = load_paths()
    targets = {split: paths[f"split_{split}"] for split in SPLITS}
    if not smoke and not overwrite:
        existing = [str(path) for path in targets.values() if path.exists()]
        if existing:
            raise FileExistsError(f"split files already exist: {existing}. Pass --overwrite to replace them.")

    folder = paths["outputs_dir"] / ("generated_texts-smoke" if smoke else "generated_texts")
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / "run.yaml"
    settings_now = {k: v for k, v in config.items() if k != "smoke"}
    if meta_path.exists():
        previous = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        if previous.get("config") != settings_now:
            raise ValueError(f"{folder} was started with another config; move that folder away first")
    has_proverb = _source_proverb_filter(filter_proverbs)
    try:
        has_proverb("")  # a missing lexicon should stop the run before the model is downloaded
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{error}. Without a lexicon yet, pass --no-proverb-filter.") from error

    record = {
        **run_metadata(settings_now, step="generate_texts"),
        "smoke": smoke,
        "proverb_filter": filter_proverbs,
        "matcher": f"{matching.find_proverbs.__module__}.{matching.find_proverbs.__name__}",
        "status": "running",
    }

    def save_record() -> None:
        meta_path.write_text(yaml.safe_dump(record, allow_unicode=True, sort_keys=False), encoding="utf-8")

    save_record()  # before generating, so a disconnect cannot hide which config was used
    generate = generator or load_generator(config)

    filters = config["filters"]
    batch_size = int(config["generation"]["batch_size"])
    accepted_words: list[set[str]] = []
    rejected: Counter = Counter()
    report = {}
    for split in SPLITS:
        output = folder / f"{split}.jsonl"
        rows = _read_rows(output)
        output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        accepted_words.extend(set(_words(r["text"])) for r in rows)
        wanted = int(config["counts"][split])
        limit = wanted * int(filters["max_attempts_per_text"])
        # Seeded by split and progress, so resuming after a stop does not repeat the same draws.
        rng = random.Random(f"{config['seed']}-{split}-{len(rows)}")
        attempts = 0
        with output.open("a", encoding="utf-8") as handle, (folder / "rejected.jsonl").open(
            "a", encoding="utf-8"
        ) as rejected_handle:
            while len(rows) < wanted:
                if attempts >= limit:
                    raise RuntimeError(
                        f"{split}: only {len(rows)} of {wanted} texts after {attempts} attempts. "
                        f"Rejections: {dict(rejected)}. Check the prompt and filters."
                    )
                plans = [_build_prompt(config, split, rng) for _ in range(batch_size)]
                for (_, persona_id, topic), raw in zip(
                    plans, generate([plan[0] for plan in plans]), strict=True
                ):
                    attempts += 1
                    if len(rows) >= wanted:
                        break
                    text = trim_to_last_sentence(clean_text(raw))
                    reason = rejection_reason(text, filters) if text else "empty"
                    words = set(_words(text))
                    if reason is None and has_proverb(text):
                        reason = "contains_proverb"
                    if reason is None and is_near_duplicate(
                        words, accepted_words, float(filters["max_duplicate_similarity"])
                    ):
                        reason = "near_duplicate"
                    if reason:
                        rejected[reason] += 1
                        rejected_handle.write(
                            json.dumps({"split": split, "reason": reason, "raw": raw}, ensure_ascii=False) + "\n"
                        )
                        rejected_handle.flush()
                        continue
                    row = {
                        "text_id": f"{split}-{len(rows):05d}",
                        "text": text,
                        "persona_id": persona_id,
                        "topic": topic,
                        "split": split,
                    }
                    validate_split_row(row)
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    rows.append(row)
                    accepted_words.append(words)
        report[split] = {"texts": len(rows), "attempts_this_session": attempts}

    record.update(status="completed", rejections_this_session=dict(rejected), report=report)
    save_record()

    if not smoke:
        for split, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / f"{split}.jsonl", target)
    return folder


def textgen_problems(config: Mapping[str, Any]) -> list[str]:
    from spreekwoord.provenance import load_data_sources
    from spreekwoord.runmeta import git_state

    problems = []
    if not config["model"].get("revision"):
        problems.append("model.revision in configs/generate_texts.yaml must be pinned to a commit hash")
    recorded = (load_data_sources().get("input_texts") or {}).get("model")
    if recorded != config["model"]["name_or_path"]:
        problems.append(f"configs/data_sources.yaml names {recorded!r} as the text generator, not the configured model")
    git = git_state()
    if not git["commit"]:
        problems.append(f"no git commit available: {git['error']}")
    elif git["dirty"]:
        problems.append("the git tree has uncommitted changes; commit first so the texts can be traced")
    return problems
