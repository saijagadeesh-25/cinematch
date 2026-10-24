"""Query embeddings - same code as src/cinematch/search/embedder.py (a test checks).

Production model: a fastembed (ONNX Runtime, no PyTorch) sentence-embedding model,
BAAI/bge-small-en-v1.5 by default - 384 dimensions, ~130 MB, fast on a laptop CPU.
The backend image bakes in the same model, so queries and movies live in one space.

"hash:<dim>" selects a tiny deterministic bag-of-words embedder used by the tests (no
download, no network). It is good enough to check plumbing, not for real search.

This file is copied into the backend image, so it only depends on numpy (+ fastembed).
"""

from __future__ import annotations

import os
import re
import zlib
from typing import Iterable, Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    model_name: str
    dim: int

    def passages(self, texts: list[str], batch_size: int = 256) -> np.ndarray: ...

    def query(self, text: str) -> np.ndarray: ...


def normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


class FastEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: str | None = None,
                 threads: int | None = None):  # fmt: skip
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(
            model_name, cache_dir=cache_dir or os.environ.get("FASTEMBED_CACHE_PATH"),
            threads=threads,
        )  # fmt: skip
        self.dim = int(self.query("dimension probe").shape[0])

    def passages(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        return normalize(np.stack(list(self._model.passage_embed(texts, batch_size=batch_size))))

    def query(self, text: str) -> np.ndarray:
        return normalize(next(iter(self._model.query_embed(text))))


_TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder (tests only)."""

    def __init__(self, dim: int = 64):
        self.model_name = f"hash:{dim}"
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in _TOKEN.findall(text.lower()):
            h = zlib.crc32(tok.encode())
            vec[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        if not vec.any():
            vec[0] = 1.0
        return vec

    def passages(self, texts: Iterable[str], batch_size: int = 256) -> np.ndarray:
        return normalize(np.stack([self._one(t) for t in texts]))

    def query(self, text: str) -> np.ndarray:
        return normalize(self._one(text))


def get_embedder(model_name: str = DEFAULT_MODEL, cache_dir: str | None = None) -> Embedder:
    if model_name.startswith("hash:"):
        return HashEmbedder(int(model_name.split(":", 1)[1]))
    return FastEmbedder(model_name, cache_dir=cache_dir)
