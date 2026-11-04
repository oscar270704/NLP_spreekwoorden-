"""Sentence embeddings for the reward and for retrieval.

`transformer` is the real backend. `hashing` needs no download and is only for tests and smoke
runs: it compares letters, not meaning, and spreekwoord.guards refuses it for real runs.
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


def cosine(embedder: Any, left: str, right: str) -> float:
    """Cosine similarity for vectors of unit length, or 0.0 for a vector without content."""
    import numpy as np

    a, b = embedder.encode([left, right])
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / norm if norm else 0.0
