"""Sentence embeddings and NLI scores for the reward and for retrieval.

Embedders: `transformer` is the real backend. `hashing` needs no download and is only for tests and
smoke runs: it compares letters, not meaning, and spreekwoord.guards refuses it for real runs.
NLI (the config's `nli` section): `transformer` gives P(entailment) from a Hugging Face NLI model;
`overlap` counts shared words and, like `hashing`, is refused for real runs.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class HashingEmbedder:
    def __init__(self) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vectorizer = HashingVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), n_features=2**14, alternate_sign=False, norm="l2"
        )

    def encode(self, texts: Sequence[str]):
        return self._vectorizer.transform(list(texts)).toarray()


class TransformerEmbedder:
    """Mean pooling over a Hugging Face encoder, with unit-length vectors."""

    def __init__(self, settings: Mapping[str, Any]) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = settings.get("device", "auto")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        name, revision = settings["model"], settings.get("revision")
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModel.from_pretrained(name, revision=revision).to(self.device).eval()
        self.batch_size = int(settings.get("batch_size", 32))
        self.max_length = int(settings.get("max_length", 256))

    def encode(self, texts: Sequence[str]):
        import numpy as np
        import torch

        batches = []
        for start in range(0, len(texts), self.batch_size):
            encoded = self.tokenizer(
                list(texts[start : start + self.batch_size]),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, dim=1)
            batches.append(pooled.float().cpu().numpy())
        return np.concatenate(batches, axis=0)


class CachedEmbedder:
    """Remembers vectors, because the same source and paraphrases return in every training step."""

    def __init__(self, embedder: Any, max_items: int = 50_000) -> None:
        self._embedder = embedder
        self._cache: dict[str, Any] = {}
        self._max_items = max_items

    def encode(self, texts: Sequence[str]):
        import numpy as np

        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            if len(self._cache) + len(missing) > self._max_items:
                self._cache.clear()
            self._cache.update(zip(missing, self._embedder.encode(missing), strict=True))
        return np.stack([self._cache[t] for t in texts])


def build_embedder(settings: Mapping[str, Any]) -> CachedEmbedder:
    backend = settings.get("backend")
    if backend == "transformer":
        return CachedEmbedder(TransformerEmbedder(settings))
    if backend == "hashing":
        return CachedEmbedder(HashingEmbedder())
    raise ValueError(f"embedder.backend must be 'transformer' or 'hashing', got {backend!r}")


class OverlapNLI:
    """Stand-in for an NLI model in tests and smoke runs: the share of the hypothesis's words that the
    premise contains. It says nothing about meaning, and spreekwoord.guards refuses it for real runs."""

    def entail(self, pairs: Sequence[tuple[str, str]]):
        import re

        import numpy as np

        def words(text: str) -> set[str]:
            return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2}

        scores = []
        for premise, hypothesis in pairs:
            wanted = words(hypothesis)
            scores.append(len(wanted & words(premise)) / len(wanted) if wanted else 1.0)
        return np.asarray(scores, dtype=float)


class TransformerNLI:
    """P(entailment) from a Hugging Face NLI model, for (premise, hypothesis) pairs.

    The label is looked up in the model's id2label, so any model whose labels include "entailment"
    works. Pin `revision` to a commit hash: guards refuses an unpinned model for real runs.
    """

    def __init__(self, settings: Mapping[str, Any]) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = settings.get("device", "auto")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        name, revision = settings["model"], settings.get("revision")
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision).to(self.device).eval()
        labels = {str(label).lower(): int(index) for index, label in self.model.config.id2label.items()}
        found = [index for label, index in labels.items() if label.startswith("entail")]
        if len(found) != 1:
            raise ValueError(f"{name}: no single 'entailment' label in id2label {self.model.config.id2label}")
        self.entailment = found[0]
        self.batch_size = int(settings.get("batch_size", 32))
        self.max_length = int(settings.get("max_length", 512))

    def entail(self, pairs: Sequence[tuple[str, str]]):
        import numpy as np
        import torch

        out = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            encoded = self.tokenizer(
                [p for p, _ in batch],
                [h for _, h in batch],
                padding=True,
                truncation="only_first",
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**encoded).logits.float()
            out.append(torch.softmax(logits, dim=-1)[:, self.entailment].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


class CachedNLI:
    """Remembers scores per pair: a proverb's fit with a source returns in every training step."""

    def __init__(self, scorer: Any, max_items: int = 200_000) -> None:
        self._scorer = scorer
        self._cache: dict[tuple[str, str], float] = {}
        self._max_items = max_items

    def entail(self, pairs: Sequence[tuple[str, str]]):
        import numpy as np

        pairs = [(str(p), str(h)) for p, h in pairs]
        missing = list(dict.fromkeys(pair for pair in pairs if pair not in self._cache))
        if missing:
            if len(self._cache) + len(missing) > self._max_items:
                self._cache.clear()
            self._cache.update(zip(missing, map(float, self._scorer.entail(missing)), strict=True))
        return np.asarray([self._cache[pair] for pair in pairs], dtype=float)


def build_nli(settings: Mapping[str, Any] | None) -> CachedNLI | None:
    """The NLI scorer from the config's `nli` section, or None when the section is absent."""
    if not settings:
        return None
    backend = settings.get("backend")
    if backend == "transformer":
        return CachedNLI(TransformerNLI(settings))
    if backend == "overlap":
        return CachedNLI(OverlapNLI())
    raise ValueError(f"nli.backend must be 'transformer' or 'overlap', got {backend!r}")


def cosine(embedder: Any, left: str, right: str) -> float:
    """Cosine similarity for vectors of unit length, or 0.0 for a vector without content."""
    import numpy as np

    a, b = embedder.encode([left, right])
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / norm if norm else 0.0
