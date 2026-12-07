"""Libraries built from data: seeded (random) libraries and learned (k-means) libraries."""
from __future__ import annotations

import numpy as np

from subbit.codec import codebook, _blocks
from .catalog import Catalog

TASK_MNIST = "mnist-mlp-784-256-128-10"
TASK_CHAR = "charlm-tinyshakespeare"


def seeded_library(block: int, size: int, base_seed: int, seed_bits: int = 12, stage: int = 0,
                   task=None, score=None, source=None) -> Catalog:
    """The first ``size`` rows of subbit's codebook for ``base_seed`` (rows are i.i.d. Gaussian)."""
    if size > 2 ** seed_bits:
        raise ValueError("size exceeds the codebook")
    c = Catalog(block, meta={"kind": "seeded", "base_seed": base_seed})
    for k in range(size):
        c.add_seed(base_seed, k, seed_bits, stage, task=task, score=score, source=source)
    return c


def collect_blocks(tensors, block: int, unit: bool = True) -> np.ndarray:
    B = np.concatenate([_blocks(t, block) for t in tensors])
    if unit:
        n = np.linalg.norm(B, axis=1, keepdims=True)
        B = B / np.maximum(n, 1e-12)
    return B


def spherical_kmeans(B: np.ndarray, k: int, iters: int = 40, seed: int = 0) -> np.ndarray:
    """Sign-invariant spherical k-means (cosine distance uses |cos| because scales are signed).

    If ``k`` is at least the number of data blocks, the library simply holds every
    (unit-normalised) block, plus random extra rows if ``k`` is larger.  Such a
    library memorises the model: see the README.
    """
    rng = np.random.default_rng(seed)
    n = B.shape[0]
    if k >= n:
        C = B.copy()
        if k > n:
            extra = rng.standard_normal((k - n, B.shape[1])).astype(np.float32)
            C = np.concatenate([C, extra / np.linalg.norm(extra, axis=1, keepdims=True)])
        return C
    C = B[rng.choice(n, k, replace=False)].copy()
    for _ in range(iters):
        S = np.abs(B @ C.T)
        a = S.argmax(1)
        sign = np.sign((B * C[a]).sum(1))
        sign[sign == 0] = 1
        newC = np.zeros_like(C)
        np.add.at(newC, a, B * sign[:, None])
        nrm = np.linalg.norm(newC, axis=1, keepdims=True)
        empty = nrm[:, 0] < 1e-9
        if empty.any():   # re-seed empty clusters from random data points
            newC[empty] = B[rng.choice(n, int(empty.sum()), replace=False)]
            nrm = np.linalg.norm(newC, axis=1, keepdims=True)
        C = newC / np.maximum(nrm, 1e-12)
    return C


def learned_library(tensors, block: int, size: int, seed: int = 0, task=None,
                    source=None, iters: int = 40) -> Catalog:
    B = collect_blocks(tensors, block)
    C = spherical_kmeans(B, size, iters, seed)
    c = Catalog(block, meta={"kind": "learned", "algorithm": "sign-invariant spherical k-means",
                             "seed": seed, "iters": iters})
    for v in C:
        c.add_vector(v, task=task, source=source)
    return c
