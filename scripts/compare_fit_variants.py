#!/usr/bin/env python3
"""Compare ways of measuring proverb fit against the dev ratings (`toepasselijkheid`).

    uv run python scripts/compare_fit_variants.py --config configs/train.v8.yaml \
        [--generations data/interim/reward_check/dev_v7_generations.jsonl] \
        [--ratings data/interim/reward_check/dev_v7_claude_ratings.csv]

Dev only (AGENTS.md rule 4). For each rewrite it finds the proverbs with find_proverbs, scores each
with every variant below, averages per text, and prints the Spearman correlation with the rated fit.
Nothing is written except outputs/diagnostics/fit_variants.json.

Variants (premise => hypothesis, with the lexicon meaning as hypothesis unless said otherwise):
  nli_current       max over the whole source and each sentence: what reward v8 does now
  nli_sentences     max over the source sentences only
  nli_local         the completion sentence holding the proverb (proverb cut out) and the one before it
  nli_ratio_*       P(entail) / (P(entail) + P(contradict)): ignores "neutral", which NLI models give
                    to general statements such as proverb meanings
  nli_template_*    the meaning wrapped as "In deze situatie geldt: <meaning>"
  emb_sentences     cosine between meaning and the best source sentence (the configured embedder)
  emb_local         cosine between meaning and the local context, as nli_local
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

TEMPLATE = "In deze situatie geldt: {}"


def sentences(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"[.!?…]+(?=\s|$)", text) if p.strip()]


def local_context(completion: str, span: list[int]) -> str:
    """The sentence holding the proverb, proverb cut out, plus the sentence before it."""
    ends = [m.end() for m in re.finditer(r"[.!?…]+(?=\s|$)", completion)]
    starts = [0, *ends]
    index = next((i for i, end in enumerate(ends) if span[0] < end), len(ends))
    start = starts[max(0, index - 1)]
    end = ends[index] if index < len(ends) else len(completion)
    return (completion[start : span[0]] + " " + completion[span[1] : end]).strip()


class NLI:
    def __init__(self, settings):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(settings["model"], revision=settings.get("revision"))
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(settings["model"], revision=settings.get("revision"))
            .to(self.device)
            .eval()
        )
        labels = {str(v).lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.e = next(i for l, i in labels.items() if l.startswith("entail"))
        self.c = next(i for l, i in labels.items() if l.startswith("contra"))
        self.cache: dict = {}

    def probs(self, pairs):
        """(P(entail), P(contradict)) per pair."""
        missing = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        for i in range(0, len(missing), 32):
            batch = missing[i : i + 32]
            enc = self.tok([p for p, _ in batch], [h for _, h in batch], padding=True, truncation="only_first",
                           max_length=512, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                sm = self.torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
            for pair, row in zip(batch, sm):
                self.cache[pair] = (float(row[self.e]), float(row[self.c]))
        return [self.cache[p] for p in pairs]


def variants_for(source: str, completion: str, span: list[int], meaning: str, nli, cosine) -> dict[str, float]:
    sents = sentences(source)
    local = local_context(completion, span)
    out = {}
    for name, hyp in (("", meaning), ("_template", TEMPLATE.format(meaning))):
        whole = nli.probs([(source, hyp)])[0]
        per = nli.probs([(s, hyp) for s in sents]) or [whole]
        loc = nli.probs([(local, hyp)])[0] if local else (0.0, 0.0)
        ratio = lambda ec: ec[0] / (ec[0] + ec[1] + 1e-9)  # noqa: E731
        if not name:
            out["nli_current"] = max([whole[0], *[p[0] for p in per]])
            out["nli_sentences"] = max(p[0] for p in per)
            out["nli_local"] = loc[0]
        else:
            out["nli_template_sentences"] = max(p[0] for p in per)
            out["nli_template_local"] = loc[0]
        out[f"nli_ratio{name}_sentences"] = max(ratio(p) for p in per)
        out[f"nli_ratio{name}_local"] = ratio(loc) if local else 0.0
    out["emb_sentences"] = max(cosine(meaning, s) for s in sents or [source])
    out["emb_local"] = cosine(meaning, local) if local else 0.0
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO / "configs" / "train.v8.yaml"))
    parser.add_argument("--generations", default=str(REPO / "data/interim/reward_check/dev_v7_generations.jsonl"))
    parser.add_argument("--ratings", default=str(REPO / "data/interim/reward_check/dev_v7_claude_ratings.csv"))
    args = parser.parse_args(argv)

    from spreekwoord.config import load_train_config
    from spreekwoord.data import read_lexicon
    from spreekwoord.diagnostics import read_human_scores
    from spreekwoord.lexicon_filter import ignored_ids
    from spreekwoord.matching import find_proverbs
    from spreekwoord.paths import load_paths
    from spreekwoord.reward import resolve_overlaps
    from spreekwoord.semantic import build_embedder, cosine
    from spreekwoord.validation import _bootstrap, _spearman

    config = load_train_config(args.config)
    lexicon = read_lexicon()
    meaning = {e["proverb_id"]: e["paraphrase"] for e in lexicon}
    ignored = ignored_ids(lexicon, config)
    ratings = read_human_scores(args.ratings)
    embedder = build_embedder(config["embedder"])
    nli = NLI(config["nli"])

    per_text: dict[str, dict[str, float]] = {}
    for line in Path(args.generations).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["text_id"] not in ratings or "passendheid" not in ratings[row["text_id"]]:
            continue
        matches = resolve_overlaps(
            [m for m in find_proverbs(row["completion"]) if m["proverb_id"] not in ignored], row["candidate_ids"]
        )
        if not matches:
            continue
        scores = [
            variants_for(row["source_text"], row["completion"], m["span"], meaning[m["proverb_id"]], nli,
                         lambda a, b: cosine(embedder, a, b))
            for m in matches
        ]
        per_text[row["text_id"]] = {k: mean(s[k] for s in scores) for k in scores[0]}

    ids = sorted(per_text)
    human = [ratings[i]["passendheid"] for i in ids]
    report = {"n_texts_with_a_proverb": len(ids), "variants": {}}
    print(f"{len(ids)} dev-teksten met een herkend spreekwoord\n")
    print(f"{'variant':28s} {'Spearman':>9s}  95%-interval")
    for name in per_text[ids[0]]:
        xs = [per_text[i][name] for i in ids]
        rho = _spearman(xs, human)
        low, high = _bootstrap(xs, human, _spearman, seed=config["seed"], resamples=2000)
        report["variants"][name] = {"spearman": rho, "ci_low": low, "ci_high": high, "mean": mean(xs)}
        print(f"{name:28s} {rho:+9.3f}  [{low:+.2f}, {high:+.2f}]   gemiddelde {mean(xs):.2f}")
    out = load_paths()["outputs_dir"] / "diagnostics" / "fit_variants.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report["per_text"] = per_text
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
