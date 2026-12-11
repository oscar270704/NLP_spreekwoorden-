#!/usr/bin/env python3
"""Maak de bestanden voor de dataset op Hugging Face (instellingen in configs/release.yaml).

Schrijft in <out_dir>:
- lexicon.jsonl: proverb_id, canonical_form, variants, paraphrase, nagekeken, bron;
- teksten/<split>.jsonl: text_id, text, persona_id, topic, doel_proverb_id (dev heet validation);
- annotaties/pilot.jsonl, annotaties/onzeker.jsonl, annotaties/dev_controle.jsonl;
- export.meta.yaml: config, git-commit en aantallen (regel 3).
De dataset card (README.md) wordt niet aangeraakt.

Gebruik:  python scripts/export_release.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spreekwoord.annotation import read_xlsx_rows  # noqa: E402
from spreekwoord.paths import load_paths  # noqa: E402
from spreekwoord.runmeta import run_metadata, write_meta  # noqa: E402

CONFIG = ROOT / "configs" / "release.yaml"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def clean(value):
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def export_lexicon(cfg: dict) -> list[dict]:
    lexicon_cfg = yaml.safe_load((ROOT / "configs" / "lexicon.yaml").read_text(encoding="utf-8"))
    note = lexicon_cfg["reviewed_note"]
    rows = []
    for r in read_jsonl(ROOT / cfg["lexicon"]):
        rows.append({
            "proverb_id": r["proverb_id"],
            "canonical_form": r["canonical_form"],
            "variants": r.get("variants") or [],
            "paraphrase": r["paraphrase"],
            "nagekeken": note in r["source"],
            "bron": "woorden.org",
        })
    return rows


def export_texts(cfg: dict, lexicon_ids: set[str]) -> dict[str, list[dict]]:
    paths = load_paths()
    out = {}
    for split, hf_name in cfg["splits"].items():
        texts = read_jsonl(paths[f"split_{split}"])
        targets = {t["text_id"]: t["proverb_id"] for t in read_jsonl(paths[f"split_{split}"].with_name(f"{split}_doelen.jsonl"))}
        rows = []
        for t in texts:
            target = targets[t["text_id"]]
            if target not in lexicon_ids:
                raise ValueError(f"{t['text_id']}: doelspreekwoord {target} staat niet in het lexicon")
            rows.append({k: t[k] for k in ("text_id", "text", "persona_id", "topic")} | {"doel_proverb_id": target})
        out[hf_name] = rows
    return out


def export_pilot(cfg: dict) -> list[dict]:
    p = cfg["pilot"]
    items = {r["pilot_id"]: r for r in read_jsonl(ROOT / p["items"])}
    a = {r["pilot_id"]: r for r in read_xlsx_rows(ROOT / p["annotator_a"], "Annotatie") if r.get("pilot_id")}
    b = {r["pilot_id"]: r for r in read_xlsx_rows(ROOT / p["annotator_b"], "Annotatie") if r.get("pilot_id")}
    m = {r["item"]: r for r in read_xlsx_rows(ROOT / p["betekenis"], "Betekenis") if r.get("item")}
    rows = []
    for pid in sorted(a):
        rows.append({
            "pilot_id": pid,
            "uitdrukking": a[pid]["uitdrukking"],
            "proverb_id": items.get(pid, {}).get("proverb_id"),
            "type_a": clean(a[pid]["type"]),
            "type_b": clean(b[pid]["type"]),
            "parafrase_a": clean(a[pid]["parafrase"]),
            "parafrase_b": clean(b[pid]["parafrase"]),
            "zelfde_betekenis": clean(m[pid]["zelfde betekenis"]),
        })
    return rows


def export_onzeker(cfg: dict) -> list[dict]:
    o = cfg["onzeker"]
    sheet = read_xlsx_rows(ROOT / o["invullen"], "Invullen")
    comp = {r["proverb_id"]: r for r in read_xlsx_rows(ROOT / o["vergelijking"], "Vergelijking") if r.get("proverb_id")}
    rows = []
    for r in sheet:
        if not r.get("proverb_id"):
            continue
        c = comp.get(r["proverb_id"])
        rows.append({
            "proverb_id": r["proverb_id"],
            "uitdrukking": clean(c["uitdrukking"]) if c else clean(r["uitdrukking"]),
            "reden_opname": clean(r["waarom hier"]),
            "zekerheid_voorstel": clean(c["zekerheid parafrase (oud)"]) if c else None,
            "type_voorstel": clean(c["type oud"]) if c else None,
            "type_nagekeken": clean(c["type nieuw"]) if c else clean(r["type"]),
            "parafrase_voorstel": clean(c["parafrase oud"]) if c else None,
            "parafrase_nagekeken": clean(c["parafrase nieuw"]) if c else clean(r["parafrase"]),
            "parafrase_aangepast": clean(c["betekenis aangepast"]) if c else None,
            "status": clean(c["status nieuw"]) if c else clean(r["status"]),
            "opmerking": clean(c["opmerking nieuw"]) if c else clean(r["opmerking"]),
        })
    return rows


def export_dev_controle(cfg: dict) -> list[dict]:
    rows = []
    for r in read_xlsx_rows(ROOT / cfg["dev_controle"], "Controle"):
        if not r.get("text_id"):
            continue
        rows.append({
            "text_id": r["text_id"],
            "doel_proverb_id": r["proverb_id"],
            "past": clean(r["past (ja/nee)"]),
            "reden_afwijzing": clean(r.get("reden afwijzing")),
        })
    return rows


def main() -> int:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out = ROOT / cfg["out_dir"]
    counts = {}
    lexicon = export_lexicon(cfg)
    counts["lexicon"] = write_jsonl(out / "lexicon.jsonl", lexicon)
    for name, rows in export_texts(cfg, {r["proverb_id"] for r in lexicon}).items():
        counts[f"teksten/{name}"] = write_jsonl(out / "teksten" / f"{name}.jsonl", rows)
    counts["annotaties/pilot"] = write_jsonl(out / "annotaties" / "pilot.jsonl", export_pilot(cfg))
    counts["annotaties/onzeker"] = write_jsonl(out / "annotaties" / "onzeker.jsonl", export_onzeker(cfg))
    counts["annotaties/dev_controle"] = write_jsonl(out / "annotaties" / "dev_controle.jsonl", export_dev_controle(cfg))
    write_meta(out / "export", run_metadata(cfg, step="export_release", counts=counts))
    for k, v in counts.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
