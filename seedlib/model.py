"""Model-level library coding, scale fine-tuning and exact bit accounting."""
from __future__ import annotations

import numpy as np

from subbit.nn import Adam, OTHER_PARAM_BITS
from .catalog import Catalog
from .codec import encode, decode, alpha_grad, requantize

CATALOG_REF_BITS = 256 + 32   # catalog content hash + catalog version, once per model


def compress(model, p, catalog: Catalog, scale_bits: int = 4):
    lib = catalog.vectors()
    h = catalog.content_hash()
    codes, q = {}, dict(p)
    for name in model.weight_names:
        codes[name] = encode(p[name], lib, catalog.block, scale_bits, catalog.index_bits, h)
        q[name] = decode(codes[name], lib)
    for k in q:
        if k not in codes:
            q[k] = q[k].astype(np.float16).astype(np.float32)
    return codes, q, lib


def bit_report(p, codes, library_bits: int, ns=(1, 10, 100, 1000)):
    total = sum(int(v.size) for v in p.values())
    coded_params = sum(c.numel for c in codes.values())
    other = (total - coded_params) * OTHER_PARAM_BITS
    idx_bits = sum(c.nblocks * c.index_bits for c in codes.values())
    scale_bits = sum(c.nblocks * c.scale_bits for c in codes.values())
    hdr = sum(c.header_bits() for c in codes.values()) - 256 * len(codes) + CATALOG_REF_BITS
    # each tensor header carries the 256-bit hash; count the catalog reference once per model
    model = idx_bits + scale_bits + hdr + other
    return {
        "params": total,
        "index_bits": idx_bits,
        "scale_bits": scale_bits,
        "bias_bits": other,
        "header_bits": hdr,
        "model_bits": model,
        "model_bits_per_weight": model / total,
        "library_bits": library_bits,
        **{f"amortized_bpw_N{n}": (model + library_bits / n) / total for n in ns},
    }


def finetune_scales(model, p_fp, codes, lib, X, y, steps=600, batch=256, lr=3e-3, seed=0):
    """Library indices frozen; tune only per-block scales and biases (straight-through)."""
    rng = np.random.default_rng(seed)
    alphas = {n: c.alphas().copy() for n, c in codes.items()}
    other = {k: v.copy() for k, v in p_fp.items() if k not in codes}
    opt = Adam(lr)
    for _ in range(steps):
        cur = {n: requantize(codes[n], alphas[n]) for n in codes}
        q = dict(other)
        for n, c in cur.items():
            q[n] = decode(c, lib)
        i = rng.integers(0, len(X), batch)
        _, g = model.loss_grads(q, X[i], y[i])
        upd = {f"a:{n}": alpha_grad(cur[n], lib, g[n]) for n in codes}
        upd.update({k: g[k] for k in other})
        state = {f"a:{n}": alphas[n] for n in codes}
        state.update(other)
        opt.step(state, upd)
        for n in codes:
            alphas[n] = state[f"a:{n}"]
        for k in other:
            other[k] = state[k]
    cur = {n: requantize(codes[n], alphas[n]) for n in codes}
    q = {k: v.astype(np.float16).astype(np.float32) for k, v in other.items()}
    for n, c in cur.items():
        q[n] = decode(c, lib)
    return cur, q
