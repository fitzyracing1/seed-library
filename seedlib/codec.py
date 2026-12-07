"""Encode a weight tensor as per-block indices into a shared library, plus scales."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from subbit.codec import (_blocks, quantize_alpha, dequantize_alpha)

HASH_BITS = 256   # the model stores the library's content hash so a loader knows which one


@dataclass
class LibCode:
    shape: tuple
    block: int
    scale_bits: int
    idx: np.ndarray       # (nblocks,) library index per block
    q: np.ndarray         # (nblocks,) quantised scale level
    amax: float
    lib_size: int
    index_bits: int
    lib_hash: str

    @property
    def numel(self):
        return int(np.prod(self.shape))

    @property
    def nblocks(self):
        return int(self.idx.shape[0])

    def header_bits(self):
        return HASH_BITS + 32 * len(self.shape) + 32 + 32      # hash, shape, block/scale cfg, amax

    def payload_bits(self):
        return self.nblocks * (self.index_bits + self.scale_bits)

    def model_bits(self):
        return self.payload_bits() + self.header_bits()

    def alphas(self):
        return dequantize_alpha(self.q, self.amax, self.scale_bits)


def encode(w, lib: np.ndarray, block: int, scale_bits: int = 4, index_bits: int | None = None,
           lib_hash: str = "", chunk: int = 2048) -> LibCode:
    B = _blocks(w, block)
    L = lib.shape[0]
    norms = np.sqrt((lib * lib).sum(1))
    idx = np.zeros(B.shape[0], np.int64)
    alpha = np.zeros(B.shape[0], np.float32)
    for s in range(0, B.shape[0], chunk):
        proj = B[s:s + chunk] @ lib.T
        best = np.argmax(np.abs(proj) / norms, axis=1)
        idx[s:s + chunk] = best
        alpha[s:s + chunk] = proj[np.arange(best.size), best] / norms[best] ** 2
    q, amax = quantize_alpha(alpha, scale_bits)
    ib = index_bits if index_bits is not None else (int(np.ceil(np.log2(L))) if L > 1 else 0)
    return LibCode(tuple(np.shape(w)), block, scale_bits, idx, q, float(amax), L, ib, lib_hash)


def decode_blocks(code: LibCode, lib: np.ndarray, alphas=None):
    a = code.alphas() if alphas is None else alphas
    return a[:, None] * lib[code.idx]


def decode(code: LibCode, lib: np.ndarray, alphas=None):
    return decode_blocks(code, lib, alphas).reshape(-1)[: code.numel].reshape(code.shape)


def alpha_grad(code: LibCode, lib: np.ndarray, grad_w):
    g = _blocks(grad_w, code.block)
    return (g * lib[code.idx]).sum(1)


def requantize(code: LibCode, alphas) -> LibCode:
    q, amax = quantize_alpha(alphas, code.scale_bits)
    return LibCode(code.shape, code.block, code.scale_bits, code.idx.copy(), q, float(amax),
                   code.lib_size, code.index_bits, code.lib_hash)
