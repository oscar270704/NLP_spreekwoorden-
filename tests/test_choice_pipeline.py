"""End-to-end smoke test of run v10 on CPU: SFT warm-up, GRPO on its adapter, generation, evaluation
and the two baselines, with a tiny random model, a nonsense lexicon and a hand-made fit table.

Nothing here is data or a result.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from spreekwoord.config import DEFAULT_TRAIN_CONFIG, load_train_config
from spreekwoord.judge import table_key
from spreekwoord.paths import ENV_OVERRIDE, REQUIRED_KEYS, load_paths
from tiny_model import build_tiny_model

REPO = Path(__file__).resolve().parents[1]
V10 = yaml.safe_load((REPO / "configs" / "train.v10.patch.yaml").read_text("utf-8"))
LEXICON = [
    {
        "proverb_id": pid,
        "canonical_form": form,
        "variants": [],
        "paraphrase": paraphrase,
        "type": "test only",
        "bekendheid": None,
        "regio": None,
        "source": "smoke test, not data",
        "licence": "not applicable",
    }
    for pid, form, paraphrase in [
        ("p1", "blorp de kwarg", "grompel met zorg"),
        ("p2", "zwiep na vrol", "snabbel over de trap"),
        ("p3", "knor zaf", "wiebel zonder einde"),
    ]
]
SCORES = {"p1": 5.0, "p2": 4.0, "p3": 2.0}


def text(split, i):
    return f"Zij grompelt {i} keer. Het is {split}. Daarna snabbelt zij met zorg."


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    return build_tiny_model(tmp_path_factory.mktemp("tiny_model"))


@pytest.fixture
def config(tmp_path, monkeypatch, tiny_model):
    if not DEFAULT_TRAIN_CONFIG.exists():
        pytest.skip("configs/train.yaml is not in this checkout")
    locations = {key: str(tmp_path / key) for key in REQUIRED_KEYS}
    locations["lexicon"] = str(tmp_path / "lexicon.jsonl")
    for name in ("train", "dev", "test"):
        locations[f"split_{name}"] = str(tmp_path / "splits" / f"{name}.jsonl")
    paths_file = tmp_path / "paths.yaml"
    paths_file.write_text(yaml.safe_dump(locations), encoding="utf-8")
    monkeypatch.setenv(ENV_OVERRIDE, str(paths_file))

    write_jsonl(tmp_path / "lexicon.jsonl", LEXICON)
    fit_rows = []
    for name, n in (("train", 6), ("dev", 3), ("test", 2)):
        rows = [{"text_id": f"{name}{i}", "text": text(name, i), "persona_id": "x", "topic": "y", "split": name}
                for i in range(n)]
        write_jsonl(tmp_path / "splits" / f"{name}.jsonl", rows)
        if name != "test":
            fit_rows += [{"key": table_key(r["text"], pid), "score": s} for r in rows for pid, s in SCORES.items()]
    write_jsonl(load_paths()["interim_dir"] / "fit_table" / "smoke-fit.jsonl", fit_rows)

    config = load_train_config(DEFAULT_TRAIN_CONFIG)
    config["run_name"] = "smoke-v10"
    config["embedder"] = {"backend": "hashing"}
    config["model"] = {"name_or_path": str(tiny_model), "revision": None}
    config["fit_judge"] = {"model": "not used", "table": "smoke-fit"}
    config["retrieval"].update(copy.deepcopy(V10["retrieval"]))
    config["retrieval"].update({"method": "tfidf", "min_score": None, "top_k": 3, "max_candidate_share": None,
                                "rerank": {"method": "table", "pool": 3, "min_fit": 0.5},
                                "decoys": {"share": 1.0}})
    config["retrieval"].setdefault("analyzer", "char_wb")
    config["retrieval"].setdefault("ngram_range", [3, 5])
    config["retrieval"].setdefault("fields", ["canonical_form", "paraphrase"])
    config["reward"] = copy.deepcopy(V10["reward"])
    config["reward"]["place"].update({"embedder": "reward", "embedder_device": None})  # hashing, no download
    config["prompt"] = copy.deepcopy(V10["prompt"])
    config["lora"] = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"]}
    config["sft"] = {"max_steps": 2, "batch_size": 2, "max_length": 1024, "logging_steps": 1, "learning_rate": 1e-3}
    config["grpo"] = {
        "max_steps": 2, "num_generations": 2, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 1,
        "max_completion_length": 8, "logging_steps": 1, "save_steps": 1, "save_total_limit": 1, "report_to": "none",
        "log_completions": False, "gradient_checkpointing": False, "beta": 0.0, "loss_type": "dr_grpo",
        "learning_rate": 1e-5,
    }
    config["generation"].update({"max_new_tokens": 8, "batch_size": 2, "do_sample": False})
    return config


def test_sft_then_grpo_then_generate_and_evaluate(config):
    from spreekwoord.choice import sft_rows
    from spreekwoord.evaluation import evaluate
    from spreekwoord.generation import generate
    from spreekwoord.sft import run_sft
    from spreekwoord.training import train

    stats = {}
    rows = sft_rows(config, stats=stats)
    assert len(rows) == 6 and stats["decoys"] == 6
    # p1 fits best and the last sentence is no moral for it, so "achteraan" (end) wins.
    targets = [r["completion"][0]["content"] for r in rows]
    assert all(t.startswith("Spreekwoord: ") and t.endswith("Plek: achteraan") for t in targets)

    with pytest.raises(SystemExit, match="sft"):
        train(config)  # GRPO without the warm-up the config asks for
    adapter = run_sft(config)
    assert (adapter / "adapter_config.json").exists()
    assert run_sft(config) == adapter  # same settings: nothing to do
    changed = copy.deepcopy(config)
    changed["sft"]["learning_rate"] = 5e-4
    with pytest.raises(ValueError, match="other settings"):
        run_sft(changed)

    run_dir = train(config)
    meta = yaml.safe_load((run_dir / "run_meta.yaml").read_text(encoding="utf-8"))
    assert meta["sessions"][0]["sft_adapter"] == str(adapter)
    log = json.loads((run_dir / "log_history.json").read_text(encoding="utf-8"))
    assert any("choice/unparsed" in entry for entry in log)

    generations = generate(config, "dev", adapter=run_dir / "adapter")
    out = [json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines()]
    assert all("answer" in r and isinstance(r["completion"], str) for r in out)
    report = json.loads(evaluate(generations, config).read_text(encoding="utf-8"))
    assert report["n"] == 3 and report["choice"] is not None


def test_baselines(config):
    from spreekwoord.choice import choice_baseline
    from spreekwoord.evaluation import evaluate

    best = choice_baseline(config, "dev", policy="best")
    rows = [json.loads(line) for line in best.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        number = int(r["answer"].splitlines()[0].split(":")[1])
        assert r["candidate_ids"][number - 1] == "p1"
        assert r["completion"] == r["source_text"] + " Blorp de kwarg."
    report = json.loads(evaluate(best, config).read_text(encoding="utf-8"))
    assert report["choice"]["matches_best"] == 1.0 and report["mean"]["total"] == pytest.approx(1.0)

    first = choice_baseline(config, "dev", policy="first")
    report = json.loads(evaluate(first, config).read_text(encoding="utf-8"))
    assert report["choice"]["first_candidate"] == 1.0 and report["choice"]["kinds"] == {"choice": 3}
    with pytest.raises(PermissionError):
        choice_baseline(config, "test")


def test_moral_sheet_and_check(config, tmp_path):
    from spreekwoord.moral import moral_check_sheet, moral_sheet

    config["reward"]["place"]["require_most_similar"] = False
    sheet = moral_sheet(config, "dev", n=3)
    text = sheet.read_text(encoding="utf-8-sig")
    assert "similarity" not in text  # blind: the scores are in key.json
    with pytest.raises(FileExistsError):
        moral_sheet(config, "dev", n=3)
    with pytest.raises(PermissionError):
        moral_sheet(config, "test")
    with pytest.raises(ValueError, match="at least 10"):
        moral_check_sheet(sheet.parent)


def test_more_baselines(config):
    from spreekwoord.choice import choice_baseline

    for policy in ("random", "random-end", "best-end"):
        path = choice_baseline(config, "dev", policy=policy)
        assert path.parent.name == f"generations-{policy}"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 3
        if policy.endswith("-end"):
            assert all(r["answer"].endswith("Plek: achteraan") for r in rows)
        if policy == "best-end":
            assert all(r["candidate_ids"][int(r["answer"].split()[1]) - 1] == "p1" for r in rows)
    again = choice_baseline(config, "dev", policy="random")
    assert again.read_text(encoding="utf-8") == path.parent.parent.joinpath("generations-random", "dev.jsonl").read_text(encoding="utf-8")


def test_text_share_splits_the_train_texts_between_sft_and_grpo(config):
    from spreekwoord.choice import sft_rows
    from spreekwoord.training import build_dataset

    config["sft"]["text_share"] = 0.5
    stats = {}
    rows = sft_rows(config, stats=stats)
    grpo = build_dataset(config, "train", part="grpo")
    sft_texts = {r["prompt"][-1]["content"] for r in rows}
    grpo_texts = {p[-1]["content"] for p in grpo["prompt"]}
    assert sft_texts.isdisjoint(grpo_texts) and len(rows) + len(grpo) == 6
    assert stats["part"] == "sft" and stats["rows_other_part"] == 6 - len(rows)
