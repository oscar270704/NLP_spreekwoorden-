"""Training config, device detection, prompts and run metadata."""
from __future__ import annotations

import dataclasses
import json

import pytest
import yaml

from spreekwoord.config import DEFAULT_TRAIN_CONFIG, apply_smoke, config_hash, load_train_config
from spreekwoord.device import DeviceInfo, detect_device, precision_settings
from spreekwoord.prompts import build_messages
from spreekwoord.runmeta import git_state, run_metadata, write_meta


# --- config ---------------------------------------------------------------------------------


def test_repo_train_config_is_valid():
    config = load_train_config(DEFAULT_TRAIN_CONFIG)
    assert isinstance(config["seed"], int)
    assert config["grpo"]["num_generations"] >= 2


def test_grpo_section_only_holds_real_grpoconfig_fields():
    from trl import GRPOConfig

    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    assert set(load_train_config(DEFAULT_TRAIN_CONFIG)["grpo"]) <= fields


@pytest.mark.parametrize("key", ["seed", "bf16", "fp16", "output_dir", "reward_weights", "use_cpu"])
def test_grpo_section_rejects_keys_set_elsewhere(tmp_path, key):
    config = yaml.safe_load(DEFAULT_TRAIN_CONFIG.read_text(encoding="utf-8"))
    config["grpo"][key] = 1
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_train_config(path)


def test_unknown_grpo_key_is_rejected(tmp_path):
    config = yaml.safe_load(DEFAULT_TRAIN_CONFIG.read_text(encoding="utf-8"))
    config["grpo"]["not_a_real_field"] = 1
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="not_a_real_field"):
        load_train_config(path)


def test_missing_section_is_rejected(tmp_path):
    config = yaml.safe_load(DEFAULT_TRAIN_CONFIG.read_text(encoding="utf-8"))
    del config["reward"]
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="reward"):
        load_train_config(path)


def test_smoke_overrides_are_applied_and_renamed():
    config = load_train_config(DEFAULT_TRAIN_CONFIG)
    smoke = apply_smoke(config)
    assert smoke["run_name"] == config["run_name"] + "-smoke"
    for key, value in config["smoke"]["grpo"].items():
        assert smoke["grpo"][key] == value
    assert config["grpo"] != smoke["grpo"]  # the original is not mutated


def test_config_hash_is_stable_and_sensitive():
    config = load_train_config(DEFAULT_TRAIN_CONFIG)
    assert config_hash(config) == config_hash(json.loads(json.dumps(config)))
    assert config_hash(config) != config_hash({**config, "seed": config["seed"] + 1})


def test_colab_paths_config_has_the_same_keys():
    from spreekwoord.paths import DEFAULT_CONFIG, REPO_ROOT, load_paths

    colab = load_paths(REPO_ROOT / "configs" / "paths.colab.yaml")
    default = load_paths(DEFAULT_CONFIG)
    assert colab.keys() == default.keys()
    assert {k: v for k, v in colab.items() if k != "outputs_dir"} == {
        k: v for k, v in default.items() if k != "outputs_dir"
    }


# --- device ---------------------------------------------------------------------------------


def test_detect_device_returns_a_known_type():
    assert detect_device().type in {"cuda", "mps", "cpu"}


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        (DeviceInfo("cuda", "A100", bf16=True), {"bf16": True, "fp16": False}),
        (DeviceInfo("cuda", "T4", bf16=False), {"bf16": False, "fp16": True}),
        (DeviceInfo("mps", "mps", bf16=False), {"bf16": False, "fp16": False}),
        (DeviceInfo("cpu", "cpu", bf16=False), {"bf16": False, "fp16": False}),
    ],
)
def test_precision_follows_the_device(device, expected):
    settings = precision_settings(device)
    assert {k: settings[k] for k in ("bf16", "fp16")} == expected
    assert settings["use_cpu"] is (device.type == "cpu")


# --- prompts --------------------------------------------------------------------------------


def test_prompt_holds_text_and_candidates():
    entries = [
        {"canonical_form": "blorp de kwarg", "paraphrase": "uitleg één"},
        {"canonical_form": "zwiep na vrol", "paraphrase": "uitleg twee"},
    ]
    settings = {"system": "Systeem.", "user": "Kandidaten:\n{candidates}\n\nTekst:\n{text}"}
    messages = build_messages("Mijn tekst.", entries, settings)
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert "Mijn tekst." in user
    assert "blorp de kwarg" in user and "uitleg twee" in user
    assert user.index("blorp") < user.index("zwiep")


def test_prompt_without_system_message():
    messages = build_messages("t", [], {"system": "", "user": "{candidates}|{text}"})
    assert messages == [{"role": "user", "content": "(geen)|t"}]


def test_repo_prompt_template_formats():
    config = load_train_config(DEFAULT_TRAIN_CONFIG)
    build_messages("t", [{"canonical_form": "a", "paraphrase": "b"}], config["prompt"])


# --- run metadata ---------------------------------------------------------------------------


def test_run_metadata_records_seed_config_and_commit():
    config = {"seed": 7, "x": 1}
    meta = run_metadata(config, step="test")
    assert meta["seed"] == 7
    assert meta["config"] == config
    assert "commit" in meta["git"]
    assert meta["step"] == "test"
    json.dumps(meta)


def test_git_state_never_invents_a_commit(tmp_path):
    state = git_state(tmp_path)  # not a repository
    assert state["commit"] is None
    assert state["error"]


def test_write_meta_puts_a_sidecar_next_to_the_output(tmp_path):
    output = tmp_path / "out.jsonl"
    output.write_text("", encoding="utf-8")
    sidecar = write_meta(output, {"seed": 1})
    assert sidecar.name == "out.jsonl.meta.yaml"
    assert yaml.safe_load(sidecar.read_text(encoding="utf-8")) == {"seed": 1}
