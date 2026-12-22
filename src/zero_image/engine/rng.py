"""Deterministic seeded RNG helpers."""

from __future__ import annotations

import numpy as np


def make_rng(seed: int | None) -> np.random.Generator:
    """Create a NumPy Generator from a seed (None → fresh random seed)."""
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2**32))
    return np.random.default_rng(int(seed))


def derive_seed(seed: int, *salt: int | str) -> int:
    """Derive a stable sub-seed from a base seed and salt values."""
    ss = np.random.SeedSequence([int(seed) % (2**32)] + [
        (int(s) if isinstance(s, (int, np.integer)) else sum(ord(c) * (i + 1) for i, c in enumerate(str(s))) + 7919)
        for s in salt
    ])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def random_seed() -> int:
    return int(np.random.SeedSequence().entropy % (2**32))
