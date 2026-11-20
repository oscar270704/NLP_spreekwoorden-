"""End-to-end smoke test on CPU: train, resume, generate and evaluate with a tiny random model.

Nonsense lexicon and texts in a temp directory; nothing here is data or a result.
"""
from __future__ import annotations
from spreekwoord.device import detect_device

import json

import pytest
import yaml

from spreekwoord.config import DEFAULT_TRAIN_CONFIG, load_train_config
from spreekwoord.paths import ENV_OVERRIDE, REQUIRED_KEYS, load_paths
from tiny_model import build_tiny_model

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


def split_rows(split, n):
    return [
        {
            "text_id": f"{split}{i}",
            "text": f"Zij grompelt {i} keer met zorg. Daarna snabbelt zij.",
            "persona_id": "x",
            "topic": "y",
            "split": split,
        }
        for i in range(n)
    ]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    return build_tiny_model(tmp_path_factory.mktemp("tiny_model"))


@pytest.fixture
def workspace(tmp_path, monkeypatch, tiny_model):
    locations = {key: str(tmp_path / key) for key in REQUIRED_KEYS}
    locations["lexicon"] = str(tmp_path / "lexicon.jsonl")
    for name in ("train", "dev", "test"):
        locations[f"split_{name}"] = str(tmp_path / "splits" / f"{name}.jsonl")
    config_path = tmp_path / "paths.yaml"
    config_path.write_text(yaml.safe_dump(locations), encoding="utf-8")
    monkeypatch.setenv(ENV_OVERRIDE, str(config_path))

    write_jsonl(tmp_path / "lexicon.jsonl", LEXICON)
    for name, n in (("train", 4), ("dev", 3), ("test", 2)):
        write_jsonl(tmp_path / "splits" / f"{name}.jsonl", split_rows(name, n))

    config = load_train_config(DEFAULT_TRAIN_CONFIG)
    config["run_name"] = "smoke-test"
    config["embedder"] = {"backend": "hashing"}
    config["retrieval"]["method"] = "tfidf"
    config["retrieval"]["min_score"] = None
    config["model"] = {"name_or_path": str(tiny_model), "revision": None}
    config["grpo"].update(
        {
            "max_steps": 2,
            "num_generations": 2,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "max_completion_length": 8,
            "logging_steps": 1,
            "save_steps": 1,
            "save_total_limit": 1,
            "report_to": "none",
            "log_completions": False,
            "gradient_checkpointing": False,
        }
    )
    config["generation"].update({"max_new_tokens": 8, "batch_size": 2})
    return config


def test_train_resume_generate_evaluate(workspace):
    from spreekwoord.evaluation import evaluate
    from spreekwoord.generation import generate
    from spreekwoord.training import train

    config = workspace
    run_dir = train(config)
    outputs = load_paths()["outputs_dir"]
    assert run_dir == outputs / "runs" / "smoke-test"
    assert (run_dir / "adapter" / "adapter_config.json").exists()
    meta = yaml.safe_load((run_dir / "run_meta.yaml").read_text(encoding="utf-8"))
    assert meta["seed"] == config["seed"]
    assert meta["config"]["run_name"] == "smoke-test"
    assert "commit" in meta["git"]
    assert meta["sessions"][0]["device"]["type"] == detect_device().type
    assert meta["sessions"][0]["resumed_from"] is None
    assert meta["sessions"][0]["global_step"] == 2

    # A second session continues from the last checkpoint instead of starting over.
    config["grpo"]["max_steps"] = 3
    with pytest.raises(ValueError, match="config"):
        train(config)  # a changed config needs an explicit decision
    train(config, allow_config_change=True)
    meta = yaml.safe_load((run_dir / "run_meta.yaml").read_text(encoding="utf-8"))
    assert len(meta["sessions"]) == 2
    assert meta["sessions"][1]["resumed_from"].endswith("checkpoint-2")
    assert meta["sessions"][1]["global_step"] == 3

    generations = generate(config, "dev", adapter=run_dir / "adapter")
    rows = [json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines()]
    assert [r["text_id"] for r in rows] == ["dev0", "dev1", "dev2"]
    assert all(isinstance(r["completion"], str) for r in rows)
    assert all(r["candidate_ids"] for r in rows)
    assert (generations.parent / (generations.name + ".meta.yaml")).exists()

    # Running again resumes and does not duplicate rows.
    generate(config, "dev", adapter=run_dir / "adapter")
    assert len(generations.read_text(encoding="utf-8").splitlines()) == 3

    report_path = evaluate(generations, config)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["n"] == 3
    for key in ("proverbs", "meaning", "fit", "integration", "length", "total"):
        assert key in report["mean"]
    assert (report_path.parent / (report_path.name + ".meta.yaml")).exists()


def test_compare_writes_an_interval_for_each_metric(workspace):
    from spreekwoord.evaluation import compare, evaluate
    from spreekwoord.generation import generate

    scores = evaluate(generate(workspace, "dev", adapter=None), workspace).with_name("dev.scores.jsonl")
    report = json.loads(compare(scores, scores, workspace).read_text(encoding="utf-8"))
    assert report["n"] == 3
    # A model compared with itself has a difference of exactly zero.
    assert report["metrics"]["total"]["difference"] == 0.0
    assert report["metrics"]["total"]["ci_low"] == report["metrics"]["total"]["ci_high"] == 0.0


def test_test_split_needs_the_final_flag(workspace):
    from spreekwoord.generation import generate

    with pytest.raises(PermissionError):
        generate(workspace, "test", adapter=None)


def test_baseline_generation_without_adapter(workspace):
    from spreekwoord.generation import generate

    path = generate(workspace, "dev", adapter=None, limit=1)
    assert "base" in path.parent.name
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_retrieve_writes_candidates(workspace):
    from spreekwoord.retrieval import retrieve_split

    path = retrieve_split(workspace, "dev")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3 and rows[0]["candidate_ids"][0] == "p1"
    assert (path.parent / (path.name + ".meta.yaml")).exists()


def test_v8_config_trains_generates_and_evaluates(workspace):
    """The v8 patch (NLI fit and faithfulness, rerank, cap, train-data filters) through the whole
    pipeline, with the stand-in NLI so no model is downloaded."""
    import importlib.util

    from spreekwoord.evaluation import evaluate
    from spreekwoord.generation import generate
    from spreekwoord.paths import REPO_ROOT
    from spreekwoord.training import train

    spec = importlib.util.spec_from_file_location("make_v8_config", REPO_ROOT / "scripts" / "make_v8_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    patch = yaml.safe_load((REPO_ROOT / "configs" / "train.v8.patch.yaml").read_text(encoding="utf-8"))
    config = module.apply_patch(workspace, patch, with_prompt=True)
    config["nli"] = {"backend": "overlap"}
    config["grpo"].update({"max_completion_length": 8, "mask_truncated_completions": False})

    # The fit table, from a fake judge that finds only p1 ("grompel met zorg") fitting.
    from spreekwoord.data import read_lexicon
    from spreekwoord.judge import judge_pairs, pool_pairs

    class FakeJudge:
        def score(self, items):
            return [{"score": 5.0 if "grompel" in m else 1.0, "probs": [], "mass": 1.0} for _, _, m in items]

    lexicon = {e["proverb_id"]: e for e in read_lexicon()}
    for split in ("train", "dev"):
        judge_pairs(pool_pairs(config, split), lexicon, config, judge=FakeJudge(), progress=False)
    # 4 train texts and a 5% cap leave p1 as a candidate for one text; the other three are dropped.

    run_dir = train(config)
    meta = yaml.safe_load((run_dir / "run_meta.yaml").read_text(encoding="utf-8"))
    assert meta["sessions"][0]["train_data"] == {
        "rows": 4, "dropped_meta": 0, "dropped_without_candidates": 3, "kept": 1
    }
    generations = generate(config, "dev", adapter=run_dir / "adapter")
    rows = [json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines()]
    assert all(r["candidate_ids"] == ["p1"] for r in rows)  # p2 and p3 are judged below min_fit
    assert all(r["candidates"] == [{"proverb_id": "p1", "form": "blorp de kwarg"}] for r in rows)
    report_path = evaluate(generations, config)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert {"faithfulness", "form"} <= set(report["mean"])
    scores = [json.loads(line) for line in report_path.with_name("dev.scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert scores[0]["candidates"][0] == {"proverb_id": "p1", "form": "blorp de kwarg", "paraphrase": "grompel met zorg"}
    assert all(isinstance(s["proverbs_used"], list) for s in scores)


def test_goal_check_counts_targets_in_pool_candidates_and_judge(workspace):
    """goal-check on dev with <split>_doelen.jsonl and a fake judge that finds only p1 fitting."""
    import importlib.util

    from spreekwoord.data import read_lexicon, split_path
    from spreekwoord.diagnostics import goal_check
    from spreekwoord.judge import judge_pairs, pool_pairs
    from spreekwoord.paths import REPO_ROOT

    spec = importlib.util.spec_from_file_location("make_v8_config", REPO_ROOT / "scripts" / "make_v8_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    patch = yaml.safe_load((REPO_ROOT / "configs" / "train.v8.patch.yaml").read_text(encoding="utf-8"))
    config = module.apply_patch(workspace, patch, with_prompt=False)

    class FakeJudge:
        def score(self, items):
            return [{"score": 5.0 if "grompel" in m else 1.0, "probs": [], "mass": 1.0} for _, _, m in items]

    lexicon = {e["proverb_id"]: e for e in read_lexicon()}
    judge_pairs(pool_pairs(config, "dev"), lexicon, config, judge=FakeJudge(), progress=False)
    goals = {"dev0": "p1", "dev1": "p2", "dev2": "p1"}
    split_path("dev").with_name("dev_doelen.jsonl").write_text(
        "".join(json.dumps({"text_id": t, "proverb_id": p}) + "\n" for t, p in goals.items()), encoding="utf-8"
    )
    path, report = goal_check(config, "dev")
    assert path.exists() and report["texts"] == 3 and report["goals_not_in_lexicon"] == 0
    assert report["goal_in_pool"] == 1.0  # three proverbs, pool of 20
    assert report["goal_in_candidates"] == pytest.approx(2 / 3)  # p2 is judged below min_fit
    assert report["judge"]["goal_ranked_first_by_judge"] == pytest.approx(2 / 3)
    assert report["judge"]["pairs_missing_from_table"] == 0


def test_goal_check_needs_the_goal_file(workspace):
    from spreekwoord.diagnostics import read_goals

    with pytest.raises(FileNotFoundError, match="doelen"):
        read_goals("dev")
