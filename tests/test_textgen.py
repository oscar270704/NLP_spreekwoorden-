"""Automatic input texts. A fake generator, so no model is downloaded and nothing here is data."""
from __future__ import annotations

import copy
import itertools
import json

import pytest
import yaml

from spreekwoord.data import read_split
from spreekwoord.paths import ENV_OVERRIDE, REQUIRED_KEYS, load_paths
from spreekwoord.textgen import (
    apply_textgen_smoke,
    clean_text,
    generate_texts,
    is_near_duplicate,
    load_textgen_config,
    rejection_reason,
    textgen_problems,
)

FILTERS = {"min_words": 3, "max_words": 20, "max_duplicate_similarity": 0.8, "max_attempts_per_text": 5}
CONFIG = {
    "seed": 1,
    "model": {"name_or_path": "x", "revision": "r"},
    "counts": {"train": 3, "dev": 1, "test": 1},
    "personas": {"a": "persoon a", "b": "persoon b"},
    "topics": {"train": ["t1", "t2"], "dev": ["d1"], "test": ["e1"]},
    "styles": ["een bericht"],
    "sentences": [2],
    "prompt": "{style} {sentences} {persona} {topic}",
    "generation": {"batch_size": 2},
    "filters": FILTERS,
}


def unique_texts():
    """Texts that differ in every word, so none counts as a near-duplicate."""
    for i in itertools.count():
        yield f"Ik zag woord{i}a en ook woord{i}b maar niet woord{i}c."


def fake_generator(calls=None, source=None):
    texts = source or unique_texts()

    def generate(prompts):
        if calls is not None:
            calls.extend(prompts)
        return [next(texts) for _ in prompts]

    return generate


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    locations = {key: str(tmp_path / key) for key in REQUIRED_KEYS}
    for name in ("train", "dev", "test"):
        locations[f"split_{name}"] = str(tmp_path / "splits" / f"{name}.jsonl")
    config = tmp_path / "paths.yaml"
    config.write_text(yaml.safe_dump(locations), encoding="utf-8")
    monkeypatch.setenv(ENV_OVERRIDE, str(config))
    return tmp_path


def run(**kwargs):
    kwargs.setdefault("generator", fake_generator())
    kwargs.setdefault("filter_proverbs", False)
    return generate_texts(kwargs.pop("config", CONFIG), **kwargs)


def test_real_run_writes_valid_split_files(workspace):
    run()
    assert [len(read_split(name)) for name in ("train", "dev", "test")] == [3, 1, 1]
    assert {r["topic"] for r in read_split("dev")} == {"d1"}
    assert {r["persona_id"] for r in read_split("train")} <= {"a", "b"}


def test_no_data_sidecar_is_needed_or_written(workspace):
    run()
    assert not list((workspace / "splits").glob("*.meta.yaml"))


def test_existing_split_files_are_not_replaced_by_accident(workspace):
    run()
    with pytest.raises(FileExistsError, match="--overwrite"):
        run()


def test_smoke_never_touches_split_files(workspace):
    folder = run(smoke=True)
    assert folder.name == "generated_texts-smoke"
    assert not (workspace / "splits").exists()


def test_missing_lexicon_stops_before_the_model_is_loaded(workspace):
    def must_not_run(prompts):
        raise AssertionError("the generator must not be called")

    with pytest.raises(FileNotFoundError, match="--no-proverb-filter"):
        run(generator=must_not_run, filter_proverbs=True)


def test_run_record_has_seed_config_and_commit(workspace):
    folder = run()
    record = yaml.safe_load((folder / "run.yaml").read_text(encoding="utf-8"))
    assert record["seed"] == 1 and record["config"]["model"]["name_or_path"] == "x"
    assert "commit" in record["git"] and record["report"]["train"]["texts"] == 3


def test_stopped_run_resumes_without_generating_finished_texts(workspace):
    folder = load_paths()["outputs_dir"] / "generated_texts"
    folder.mkdir(parents=True)
    row = {"text_id": "train-00000", "text": "Al eerder gemaakt woord tekst.", "persona_id": "a", "topic": "t1", "split": "train"}
    (folder / "train.jsonl").write_text(json.dumps(row) + '\n{"text_id": "cut off', encoding="utf-8")
    run()
    rows = read_split("train")
    assert rows[0] == row and len(rows) == 3
    assert [r["text_id"] for r in rows] == ["train-00000", "train-00001", "train-00002"]


def test_changed_config_cannot_extend_an_older_run(workspace):
    run(smoke=True)
    changed = copy.deepcopy(CONFIG)
    changed["seed"] = 2
    with pytest.raises(ValueError, match="another config"):
        run(smoke=True, config=changed)


def test_gives_up_with_counts_when_everything_is_rejected(workspace):
    with pytest.raises(RuntimeError, match="only 0 of 3"):
        run(generator=fake_generator(source=itertools.repeat("te kort")))


def test_near_duplicates_across_splits_are_rejected(workspace):
    same = "Ik zag vandaag een hele mooie grote boom."
    texts = iter([same, same, *itertools.islice(unique_texts(), 20)])
    run(generator=fake_generator(source=texts))
    all_texts = [r["text"] for name in ("train", "dev", "test") for r in read_split(name)]
    assert all_texts.count(same) == 1


def test_texts_with_a_lexicon_proverb_are_rejected(workspace, monkeypatch):
    from spreekwoord import matching

    monkeypatch.setattr(matching, "find_proverbs", lambda text: [{"x": 1}] if "boom" in text else [])
    bad = "Ik zag vandaag een hele mooie grote boom."
    texts = iter([bad, *itertools.islice(unique_texts(), 20)])
    run(generator=fake_generator(source=texts), filter_proverbs=True)
    assert all("boom" not in r["text"] for r in read_split("train"))


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Ik zag een boom.", None),
        ("Te kort.", "length"),
        ("Dit is een tekst zonder einde", "cut_off"),
        ("Hier is de tekst die je vroeg.", "meta_text"),
        ("I saw that the tree is not on the hill.", "not_dutch"),
        ("Hallo [Naam vriend], ik zag een boom.", "placeholder"),
    ],
)
def test_rejection_reason(text, reason):
    assert rejection_reason(text, {"min_words": 3, "max_words": 20}) == reason


def test_clean_text_removes_quotes_and_line_breaks():
    assert clean_text('  "Een zin.\n\nNog een zin."  ') == "Een zin. Nog een zin."


def test_near_duplicate_threshold():
    assert is_near_duplicate({"a", "b", "c", "d", "e"}, [{"a", "b", "c", "d", "e", "f"}], 0.8)
    assert not is_near_duplicate({"a", "b"}, [{"c", "d"}], 0.8)


def test_repo_config_loads_and_keeps_topics_apart():
    config = load_textgen_config()
    assert not set(config["topics"]["train"]) & set(config["topics"]["test"])
    assert apply_textgen_smoke(config)["counts"]["train"] < config["counts"]["train"]


def test_shared_topics_are_refused(tmp_path):
    config = load_textgen_config()
    config["topics"]["dev"].append(config["topics"]["test"][0])
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="shared"):
        load_textgen_config(path)


def test_unpinned_model_is_refused():
    config = load_textgen_config()
    config["model"]["revision"] = None
    assert any("revision" in p for p in textgen_problems(config))


def test_load_generator_samples_with_a_real_tiny_model(tmp_path):
    from spreekwoord.textgen import load_generator
    from tiny_model import build_tiny_model

    model = build_tiny_model(tmp_path / "tiny")
    config = {
        "model": {"name_or_path": str(model), "revision": None},
        "generation": {"max_new_tokens": 4, "temperature": 0.8, "top_p": 0.95, "batch_size": 2},
    }
    outputs = load_generator(config)(["een", "twee"])
    assert len(outputs) == 2 and all(isinstance(text, str) for text in outputs)


def test_unfinished_last_sentence_is_dropped(workspace):
    source = itertools.chain(
        (f"{text} En toen ging hij nog even" for text in unique_texts()),
    )
    run(generator=fake_generator(source=source))
    assert all(r["text"].endswith(".") for r in read_split("train"))


def test_text_without_a_sentence_end_stays_as_it_is():
    from spreekwoord.textgen import trim_to_last_sentence

    assert trim_to_last_sentence("Geen einde hier") == "Geen einde hier"
    assert trim_to_last_sentence("Een zin. En dan") == "Een zin."


def test_rejected_texts_are_kept_for_inspection(workspace):
    with pytest.raises(RuntimeError):
        run(generator=fake_generator(source=itertools.repeat("te kort")))
    rows = (workspace / "outputs_dir" / "generated_texts" / "rejected.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(rows[0]) == {"split": "train", "reason": "length", "raw": "te kort"}
