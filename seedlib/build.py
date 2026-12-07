"""Tools to build and grow a catalog from sweep results (e.g. subbit-seeds' seed_sweep.csv)."""
from __future__ import annotations

import csv

import numpy as np

from subbit.codec import encode as subbit_encode
from .catalog import Catalog

SUBBIT_SEEDS = "fitzyracing1/subbit-seeds"


def top_base_seeds(csv_path, setting: str, top: int = 10, metric: str = "acc_finetuned"):
    """Best ``base_seed`` rows of one setting in a subbit-seeds sweep CSV."""
    rows = [r for r in csv.DictReader(open(csv_path)) if r["setting"] == setting]
    rows.sort(key=lambda r: float(r[metric]), reverse=True)
    return rows[:top]


def build_from_sweep(csv_path, setting: str, block: int, top: int = 10, task=None,
                     source=SUBBIT_SEEDS) -> Catalog:
    """Catalog of whole codebooks: one entry per top base seed.

    A codebook entry stands for all ``2**seed_bits`` rows of that base seed; it is
    recorded as a single seed entry tagged ``whole codebook`` (candidate 0 is a
    placeholder row, the tag says the codebook is what was scored).
    """
    rows = top_base_seeds(csv_path, setting, top)
    if not rows:
        raise ValueError(f"no rows for setting {setting}")
    if int(rows[0]["block"]) != block:
        raise ValueError(f"setting {setting} uses block {rows[0]['block']}, not {block}")
    cat = Catalog(block, meta={"kind": "sweep-codebooks", "setting": setting, "source": source})
    for rank, r in enumerate(rows, 1):
        cat.add_seed(int(r["base_seed"]), 0, int(r["seed_bits"]), 0, task=task,
                     score={"metric": "test accuracy after scale fine-tune",
                            "value": float(r["acc_finetuned"])},
                     source=source, note=f"whole codebook, rank {rank} of setting {setting}")
    return cat


def grow_with_block_winners(catalog: Catalog, tensors, base_seed: int, seed_bits: int = 12,
                            limit: int | None = None, task=None, source=None):
    """Add the per-block winning candidates of subbit's searched codec.

    ``tensors`` are the trained weight matrices (in layer order; layer j uses
    ``base_seed + j``).  Winners are ranked by how many blocks chose them.
    Returns the number of entries added.
    """
    counts = {}
    for j, t in enumerate(tensors):
        c = subbit_encode(t, catalog.block, seed_bits, 4, 1, base_seed + j)
        for k in c.idx[0]:
            key = (base_seed + j, int(k))
            counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if limit is not None:
        ranked = ranked[:limit]
    have = {(e.get("base_seed"), e.get("candidate")) for e in catalog.entries if e["kind"] == "seed"}
    added = 0
    for (bs, k), n in ranked:
        if (bs, k) in have:
            continue
        catalog.add_seed(bs, k, seed_bits, 0, task=task,
                         score={"metric": "blocks choosing this candidate", "value": n},
                         source=source, note=f"per-block winner of base_seed {bs}")
        added += 1
    return added
