"""Embedders. All return float32 arrays of shape (n, d) and cache to disk by content hash.

    hash          deterministic lexical hashing, no model download
    for tests and offline smoke
    gtr_vec2text  GTR-T5-base exactly as the public Vec2Text inverters expect it
                  (T5 encoder, mean pooling, max 128 tokens, NOT normalised)
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

from ..paths import DATA_CACHE
from ..paths import device as pick_device
from ..registry import EMBEDDERS


class Embedder(ABC):
    name = "embedder"
    dim = 0

    @abstractmethod
    def _encode(self, texts: list[str]) -> np.ndarray: ...

    def encode(self, texts: list[str], cache: bool = True) -> np.ndarray:
        if not cache:
            return self._encode(texts).astype(np.float32)
        h = hashlib.sha1(("\x00".join(texts) + "|" + self.name).encode()).hexdigest()[:20]
        p = DATA_CACHE / "emb_cache" / f"{self.name.replace('/', '_')}_{h}.npy"
        if p.exists():
            return np.load(p)
        X = self._encode(texts).astype(np.float32)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, X)
        return X


@EMBEDDERS.register("hash")
class HashEmbedder(Embedder):
    """Lexical hashing + seeded random projection. Semantics-free, but texts sharing
    vocabulary land near each other, which is enough to exercise every pipeline stage."""

    def __init__(self, dim: int = 256, n_buckets: int = 4096, seed: int = 0, **kw):
        self.dim, self.n_buckets, self.seed = dim, n_buckets, seed
        self.name = f"hash{dim}"
        rng = np.random.default_rng(seed)
        self.P = rng.normal(size=(n_buckets, dim)).astype(np.float32) / np.sqrt(dim)

    def _encode(self, texts):
        X = np.zeros((len(texts), self.n_buckets), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z]{2,}|\d+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
                X[i, h % self.n_buckets] += 1.0 if (h >> 31) & 1 else -1.0
            X[i] = np.sign(X[i]) * np.log1p(np.abs(X[i]))
        Z = X @ self.P
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
        return Z


@EMBEDDERS.register("gtr_vec2text")
class GTRVec2Text(Embedder):
    """Reproduces vec2text's `get_gtr_embeddings`: T5EncoderModel of
    sentence-transformers/gtr-t5-base, mean-pooled over the attention mask, max_length
    128, no dense layer and no normalisation. Inversion attacks are only valid on
    embeddings produced this way."""

    def __init__(self, model: str = "sentence-transformers/gtr-t5-base", max_length: int = 128,
                 batch_size: int = 32, device: str | None = None, **kw):
        import torch
        from transformers import AutoTokenizer, T5EncoderModel
        self.name = "gtr_vec2text"
        self.dim = 768
        self.device = pick_device(device)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.enc = T5EncoderModel.from_pretrained(model).to(self.device).eval()
        self.max_length, self.batch_size = max_length, batch_size
        self._torch = torch

    def _encode(self, texts):
        torch = self._torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                b = self.tok(texts[i:i + self.batch_size], return_tensors="pt", max_length=self.max_length,
                             truncation=True, padding="max_length").to(self.device)
                h = self.enc(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
                out.append(e.float().cpu().numpy())
        return np.vstack(out)
