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
    def __init__(
        self, lexicon: Sequence[Mapping[str, Any]], settings: Mapping[str, Any], embedder: Any = None
    ):
        if not lexicon:
            raise ValueError("retrieval needs a non-empty lexicon")
        fields = list(settings["fields"])
        unknown = sorted(set(fields) - set(SEARCHABLE_FIELDS))
        if unknown or not fields:
            raise ValueError(f"retrieval.fields must be a non-empty subset of {SEARCHABLE_FIELDS}")
        self.method = settings.get("method", "tfidf")
        if self.method not in {"tfidf", "embedding"}:
            raise ValueError(f"retrieval.method must be 'tfidf' or 'embedding', got {self.method!r}")
        self.top_k = int(settings["top_k"])
        self.min_score = settings.get("min_score")
        self.entries = list(lexicon)
        self.ids = [e["proverb_id"] for e in self.entries]
        self._by_id = dict(zip(self.ids, self.entries, strict=True))
        documents = [self._document(e, fields) for e in self.entries]
        if self.method == "embedding":
            if embedder is None:
                raise ValueError("retrieval.method 'embedding' needs an embedder")
            self.embedder = embedder
            self.matrix = embedder.encode(documents)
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
            return self.matrix @ self.embedder.encode([text])[0]
        return (self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel()

    def retrieve(self, text: str, top_k: int | None = None, exclude: Collection[str] = ()) -> list[str]:
        """Best proverbs first. `exclude` removes proverbs that are already in the text."""
        import numpy as np

        k = top_k or self.top_k
        scores = self.scores(text)
        # Stable sort on the negated score keeps lexicon order among ties.
        order = np.argsort(-scores, kind="stable")
        kept = [
            self.ids[i]
            for i in order
            if self.ids[i] not in exclude and (self.min_score is None or scores[i] >= self.min_score)
        ]
        return kept[:k]

    def entry(self, proverb_id: str) -> Mapping[str, Any]:
        return self._by_id[proverb_id]


def build_retriever(config: Mapping[str, Any]) -> ProverbRetriever:
    from spreekwoord.data import read_lexicon
    from spreekwoord.semantic import build_embedder

    settings = config["retrieval"]
    embedder = build_embedder(config["embedder"]) if settings.get("method") == "embedding" else None
    return ProverbRetriever(read_lexicon(), settings, embedder=embedder)


def retrieve_split(config: Mapping[str, Any], split: str) -> Path:
    """Write the candidates for every text in a split, for inspection."""
    import json

    from spreekwoord import matching
    from spreekwoord.data import read_split
    from spreekwoord.paths import load_paths
    from spreekwoord.runmeta import run_metadata, write_meta

    retriever = build_retriever(config)
    rows = read_split(split)
    output = load_paths()["outputs_dir"] / "retrieval" / f"{split}.candidates.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            in_source = {m["proverb_id"] for m in matching.find_proverbs(row["text"])}
            record = {"text_id": row["text_id"], "candidate_ids": retriever.retrieve(row["text"], exclude=in_source)}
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
