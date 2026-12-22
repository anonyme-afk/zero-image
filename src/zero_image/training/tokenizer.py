"""Word tokeniser with character-trigram hashing for out-of-vocabulary words (from scratch)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD, UNK, BOS, EOS = 0, 1, 2, 3
_WORD_RX = re.compile(r"[a-z0-9']+")


def _words(text: str) -> list[str]:
    return _WORD_RX.findall(text.lower())[:16]


def _trigrams(word: str) -> list[str]:
    w = f"<{word}>"
    return [w[i:i + 3] for i in range(max(1, len(w) - 2))]


class SimpleTokenizer:
    def __init__(self, vocab: dict[str, int], max_len: int = 16, n_hash: int = 2048, n_hashes_per_token: int = 2):
        self.vocab = vocab
        self.max_len = max_len
        self.n_hash = n_hash
        self.n_hashes_per_token = n_hashes_per_token
        self._id2hash: dict[int, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + 4

    @classmethod
    def build(cls, captions: Iterable[str], min_freq: int = 2, max_vocab: int = 6000, **kw) -> "SimpleTokenizer":
        counts: Counter[str] = Counter()
        for c in captions:
            counts.update(_words(c))
        items = [(w, n) for w, n in counts.most_common() if n >= min_freq][:max_vocab]
        vocab = {w: i + 4 for i, (w, _) in enumerate(items)}
        return cls(vocab, **kw)

    def _hash_ids(self, word: str) -> list[int]:
        h = 0
        for g in _trigrams(word):
            h = (h * 31 + (hash(g) & 0xFFFFFF)) & 0x7FFFFFFF
        # deterministic hash (Python's str hash is salted) → recompute with a stable hash
        h = 2166136261
        for ch in word:
            h ^= ord(ch)
            h = (h * 16777619) & 0xFFFFFFFF
        out = []
        for k in range(self.n_hashes_per_token):
            out.append((h >> (k * 8)) % self.n_hash)
        return out

    def encode(self, text: str):
        words = _words(text)[: self.max_len]
        ids = [BOS]
        hashes = [[0, 0]]
        for w in words:
            if w in self.vocab:
                ids.append(self.vocab[w])
                hashes.append([0, 0])
            else:
                ids.append(UNK)
                hashes.append(self._hash_ids(w))
        ids.append(EOS)
        hashes.append([0, 0])
        return ids[: self.max_len], hashes[: self.max_len]

    def encode_batch(self, texts: list[str]):
        import torch

        enc = [self.encode(t) for t in texts]
        L = max(len(i) for i, _ in enc)
        ids = torch.zeros(len(texts), L, dtype=torch.long)
        hs = torch.zeros(len(texts), L, self.n_hashes_per_token, dtype=torch.long)
        mask = torch.zeros(len(texts), L, dtype=torch.bool)
        for b, (ii, hh) in enumerate(enc):
            ids[b, : len(ii)] = torch.tensor(ii)
            hs[b, : len(hh)] = torch.tensor(hh)
            mask[b, : len(ii)] = True
        return ids, hs, mask

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.vocab, "max_len": self.max_len, "n_hash": self.n_hash,
                                          "n_hashes_per_token": self.n_hashes_per_token}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SimpleTokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["vocab"], d["max_len"], d["n_hash"], d.get("n_hashes_per_token", 2))
