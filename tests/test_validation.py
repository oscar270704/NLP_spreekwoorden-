"""Metric validation and seed summary, on made-up generations; no model is needed."""
from __future__ import annotations

import csv
import json
import random

import pytest

from spreekwoord.validation import SCALES, analyse, make_sheets, read_ratings, seeds_summary


def write_run(root, run, folder, n=60, offset=0.0):
    path = root / run / folder / "test.jsonl"
    path.parent.mkdir(parents=True)
    gens, scores = [], []
    for i in range(n):
        tid = f"test-{i:05d}"
        gens.append({"text_id": tid, "source_text": f"Bron {i}.", "completion": f"Herschrijving {i}.", "candidate_ids": [], "source_proverb_ids": []})
        total = (i % 10) / 10 + offset
        scores.append({"text_id": tid, "total": total, "meaning": total, "fit": total, "integration": 1.0, "coverage": 1.0, "proverbs": total, "detail": {"new_ids": ["p1"] if i % 3 else []}})
    path.write_text("".join(json.dumps(r) + "\n" for r in gens), encoding="utf-8")
    path.with_name("test.scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scores), encoding="utf-8")
    return path


@pytest.fixture
def sheets(tmp_path):
    files = [write_run(tmp_path, "v7", "generations-base"), write_run(tmp_path, "v7", "generations-adapter", offset=0.2)]
    files.append(write_run(tmp_path, "v7-seed14", "generations-adapter", offset=0.2))
    return make_sheets(files, tmp_path / "sheets", raters=["a", "b"], per_source=12, seed=1, good_reward=0.5)


def fill(sheet_dir, rater, noise):
    key = json.loads((sheet_dir / "key.json").read_text(encoding="utf-8"))
    items = {i["item_id"]: i for i in key["items"]}
    rng = random.Random(rater)
    path = sheet_dir / f"beoordeling_{rater}.csv"
    rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines(), delimiter=";"))
    for row in rows[1:]:
        item = items[row[0]]
        score = max(1, min(5, round(1 + 4 * min(item["reward"]["total"], 1.0) + rng.choice([-noise, 0, noise]))))
        row[3:7] = [str(score), "nvt" if item["new_proverbs"] == 0 else str(score), str(score), str(score)]
    path.write_text("\n".join(";".join(r) for r in rows), encoding="utf-8-sig")
    return path


def test_sheets_are_blind_and_have_a_key(sheets):
    header = (sheets / "beoordeling_a.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    assert header.split(";") == ["item_id", "brontekst", "herschrijving", *SCALES, "opmerking"]
    text = (sheets / "beoordeling_a.csv").read_text(encoding="utf-8-sig")
    assert "seed14" not in text and "adapter" not in text and "v7" not in text
    key = json.loads((sheets / "key.json").read_text(encoding="utf-8"))
    assert len(key["items"]) == 36 and len(key["sources"]) == 3


def test_each_text_is_rated_once_and_sources_are_balanced(sheets):
    items = json.loads((sheets / "key.json").read_text(encoding="utf-8"))["items"]
    assert len({i["text_id"] for i in items}) == len(items)
    assert {s: sum(i["source"] == s for i in items) for s in {i["source"] for i in items}} == {
        "v7/generations-base": 12, "v7/generations-adapter": 12, "v7-seed14/generations-adapter": 12
    }


def test_raters_get_different_orders_of_the_same_items(sheets):
    def ids(rater):
        return [line.split(";")[0] for line in (sheets / f"beoordeling_{rater}.csv").read_text(encoding="utf-8-sig").splitlines()[1:]]

    assert sorted(ids("a")) == sorted(ids("b")) and ids("a") != ids("b")


def test_sheets_are_made_only_once(sheets, tmp_path):
    with pytest.raises(FileExistsError):
        make_sheets([], sheets, raters=["a", "b"], per_source=1, seed=1, good_reward=0.5)


def test_missing_scores_file_is_refused(tmp_path):
    path = write_run(tmp_path, "r", "generations-base")
    path.with_name("test.scores.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="evaluate"):
        make_sheets([path], tmp_path / "s", raters=["a", "b"], per_source=3, seed=1, good_reward=0.5)


def test_bad_ratings_are_refused(sheets):
    path = sheets / "beoordeling_a.csv"
    rows = path.read_text(encoding="utf-8-sig").splitlines()
    rows[1] = rows[1].split(";")[0] + ";x;y;7;3;3;3;"
    path.write_text("\n".join(rows), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="must be 1-5"):
        read_ratings(path, {line.split(";")[0] for line in rows[1:]})


def test_analysis_finds_the_relation_and_agreement(sheets):
    report = json.loads(analyse(sheets, {"a": fill(sheets, "a", 0), "b": fill(sheets, "b", 1)}, resamples=200).read_text(encoding="utf-8"))
    assert report["correlations"]["total vs totaal"]["spearman"] > 0.8
    assert report["rater_agreement"]["totaal"]["quadratic_weighted_kappa"] > 0.5
    assert set(report["per_source"]) == {"v7/generations-base", "v7/generations-adapter", "v7-seed14/generations-adapter"}
    assert len(report["largest_disagreements"]) == 10
    assert report["precision"]["threshold"] == 0.5


def test_seeds_summary(tmp_path):
    paths = []
    for seed, diff in ((13, 0.5), (14, 0.6), (15, 0.4)):
        path = tmp_path / f"{seed}.json"
        path.write_text(json.dumps({"n": 200, "metrics": {"total": {"difference": diff}}}), encoding="utf-8")
        paths.append(path)
    summary = json.loads(seeds_summary(paths, tmp_path / "s.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["total"]["mean"] == pytest.approx(0.5)
    assert summary["metrics"]["total"]["all_seeds_beat_baseline"]
    with pytest.raises(ValueError, match="3 seeds"):
        seeds_summary(paths[:2], tmp_path / "t.json")


def test_seed_option_makes_its_own_run(monkeypatch):
    import argparse
    import importlib.util

    from spreekwoord.paths import REPO_ROOT

    spec = importlib.util.spec_from_file_location("run_module", REPO_ROOT / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)

    config = run._load_config(argparse.Namespace(config=None, seed=99, smoke=False))
    assert config["seed"] == 99 and config["run_name"].endswith("-seed99")
    same = run._load_config(argparse.Namespace(config=None, seed=None, smoke=False))
    assert run._load_config(argparse.Namespace(config=None, seed=same["seed"], smoke=False))["run_name"] == same["run_name"]
