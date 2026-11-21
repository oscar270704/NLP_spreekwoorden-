"""Candidate proverbs for a text, by embedding similarity or TF-IDF over lexicon fields.

The index is fitted on the lexicon only, so building it never reads a split. Ranking is
deterministic: ties are broken by lexicon order.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

SEARCHABLE_FIELDS = ("paraphrase", "canonical_form", "variants")


class ProverbRetriever:
    """First stage: embedding or TF-IDF similarity between the text and lexicon fields.

    Optional second stage (`rerank` in the settings, with an NLI scorer): the first `pool` proverbs
    are ranked again by P(the text entails the proverb's meaning), and those below `min_fit` dropped.
    Run v7 got its candidates from the first stage alone, which picks proverbs about the same topic
    ("familie", "auto") whether or not they fit what happens in the text.
    """

    def __init__(
        self,
        lexicon: Sequence[Mapping[str, Any]],
        settings: Mapping[str, Any],
        embedder: Any = None,
        nli: Any = None,
        fit_table: Any = None,
    ):
        if not lexicon:
            raise ValueError("retrieval needs a non-empty lexicon")
        self.rerank = dict(settings.get("rerank") or {})
        if self.rerank:
            unknown = sorted(set(self.rerank) - {"pool", "min_fit", "method"})
            if unknown:
                raise ValueError(f"retrieval.rerank has unknown keys {unknown}")
            method = self.rerank.get("method", "nli")
            if method not in {"nli", "table"}:
                raise ValueError(f"retrieval.rerank.method must be 'nli' or 'table', got {method!r}")
            if method == "nli" and nli is None:
                raise ValueError("retrieval.rerank needs an NLI scorer (the config's `nli` section)")
            if method == "table" and fit_table is None:
                raise ValueError("retrieval.rerank.method 'table' needs a fit table (run.py judge-fit)")
        self.nli = nli
        self.fit_table = fit_table
        fields = list(settings["fields"])
        unknown = sorted(set(fields) - set(SEARCHABLE_FIELDS))
        if unknown or not fields:
            raise ValueError(f"retrieval.fields must be a non-empty subset of {SEARCHABLE_FIELDS}")
        self.method = settings.get("method", "tfidf")
        if self.method not in {"tfidf", "embedding"}:
            raise ValueError(f"retrieval.method must be 'tfidf' or 'embedding', got {self.method!r}")
        self.top_k = int(settings["top_k"])
        self.min_score = settings.get("min_score")
        # Search models such as multilingual-e5 expect "query: " before the text and "passage: " before
        # what is searched; other embedders get no prefix.
        self.query_prefix = str(settings.get("query_prefix") or "")
        self.passage_prefix = str(settings.get("passage_prefix") or "")
        self.entries = list(lexicon)
        self.ids = [e["proverb_id"] for e in self.entries]
        self._by_id = dict(zip(self.ids, self.entries, strict=True))
        documents = [self._document(e, fields) for e in self.entries]
        if self.method == "embedding":
            if embedder is None:
                raise ValueError("retrieval.method 'embedding' needs an embedder")
            self.embedder = embedder
            self.matrix = embedder.encode([self.passage_prefix + d for d in documents])
            return
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            analyzer=settings["analyzer"],
            ngram_range=tuple(settings["ngram_range"]),
            lowercase=True,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(documents)

    @staticmethod
    def _document(entry: Mapping[str, Any], fields: Sequence[str]) -> str:
        parts = []
        for field in fields:
            value = entry[field]
            parts.extend(value if isinstance(value, list) else [value])
        return " \n ".join(parts)

    def scores(self, text: str):
        if self.method == "embedding":
            return self.matrix @ self.embedder.encode([self.query_prefix + text])[0]
        return (self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel()

    def first_stage(self, text: str, exclude: Collection[str] = ()) -> list[str]:
        """Every proverb that passes the first-stage threshold, best first."""
        import numpy as np

        scores = self.scores(text)
        # Stable sort on the negated score keeps lexicon order among ties.
        order = np.argsort(-scores, kind="stable")
        return [
            self.ids[i]
            for i in order
            if self.ids[i] not in exclude and (self.min_score is None or scores[i] >= self.min_score)
        ]

    def pool(self, text: str, exclude: Collection[str] = ()) -> list[str]:
        """The proverbs the second stage looks at (the whole first stage without `rerank`)."""
        kept = self.first_stage(text, exclude)
        return kept[: int(self.rerank.get("pool", 20))] if self.rerank else kept

    def ranked(self, text: str, exclude: Collection[str] = ()) -> list[str]:
        """Every proverb that passes the thresholds, best first (before the top_k cut)."""
        if not self.rerank:
            return self.first_stage(text, exclude)
        pool = self.pool(text, exclude)
        fits = self.fits(text, pool)
        minimum = float(self.rerank.get("min_fit", 0.0))
        # sorted() is stable, so first-stage order breaks ties.
        return [pid for pid in sorted(pool, key=lambda pid: -fits[pid]) if fits[pid] >= minimum]

    def fits(self, text: str, proverb_ids: Sequence[str]) -> dict[str, float]:
        """P(text entails meaning), the best of the whole text and each sentence, as the reward does;
        or, with `method: table`, the judged fit (0 for a pair the table lacks)."""
        from spreekwoord.reward import _sentences

        if self.rerank.get("method") == "table":
            return {pid: self.fit_table.get(text, pid) or 0.0 for pid in proverb_ids}

        parts = [text, *_sentences(text)]
        pairs = [(part, self._by_id[pid]["paraphrase"]) for pid in proverb_ids for part in parts]
        scores = list(self.nli.entail(pairs)) if pairs else []
        return {pid: max(scores[i * len(parts) : (i + 1) * len(parts)]) for i, pid in enumerate(proverb_ids)}

    def retrieve(self, text: str, top_k: int | None = None, exclude: Collection[str] = ()) -> list[str]:
        """Best proverbs first. `exclude` removes proverbs that are already in the text."""
        return self.ranked(text, exclude)[: top_k or self.top_k]

    def entry(self, proverb_id: str) -> Mapping[str, Any]:
        return self._by_id[proverb_id]


def build_retriever(config: Mapping[str, Any]) -> ProverbRetriever:
    from spreekwoord.data import read_lexicon
    from spreekwoord.lexicon_filter import kept_entries
    from spreekwoord.semantic import build_embedder, build_nli

    settings = config["retrieval"]
    # retrieval.embedder: a search model for the first stage only; the reward keeps config["embedder"].
    embedder = (
        build_embedder(settings.get("embedder") or config["embedder"]) if settings.get("method") == "embedding" else None
    )
    rerank = settings.get("rerank") or {}
    nli = build_nli(config.get("nli")) if rerank and rerank.get("method", "nli") == "nli" else None
    fit_table = None
    if rerank.get("method") == "table":
        from spreekwoord.judge import FitTable, table_path

        fit_table = FitTable.load(table_path(config))
    return ProverbRetriever(
        kept_entries(read_lexicon(), config), settings, embedder=embedder, nli=nli, fit_table=fit_table
    )


def retrieve_split(config: Mapping[str, Any], split: str) -> Path:
    """Write the candidates for every text in a split, for inspection."""
    import json

    from spreekwoord.data import read_split
    from spreekwoord.paths import load_paths
    from spreekwoord.runmeta import run_metadata, write_meta

    from spreekwoord.examples import select_candidates
    from spreekwoord.lexicon_filter import describe

    retriever = build_retriever(config)
    rows = read_split(split)
    output = load_paths()["outputs_dir"] / "retrieval" / f"{split}.candidates.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    # The cap applies to the train split only, as in training.build_dataset.
    share = config["retrieval"].get("max_candidate_share") if split == "train" else None
    selected = select_candidates(rows, retriever, share)
    with output.open("w", encoding="utf-8") as handle:
        for row, (_, candidate_ids) in zip(rows, selected, strict=True):
            record = {
                "text_id": row["text_id"],
                "candidate_ids": candidate_ids,
                "candidates": [describe(pid, retriever._by_id) for pid in candidate_ids],
            }
            if retriever.rerank and candidate_ids:
                record["fit"] = {pid: round(v, 3) for pid, v in retriever.fits(row["text"], candidate_ids).items()}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_meta(
        output,
        run_metadata(
            config,
            step="retrieve",
            split=split,
            n_rows=len(rows),
        ),
    )
    return output
