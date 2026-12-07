"""Build the shipped catalogs in catalogs/ from subbit-seeds' sweep CSV and the cached MNIST MLP."""
import argparse
import csv

import numpy as np

from common import ROOT, cached_model
from subbit import nn
from seedlib import learn
from seedlib.build import build_from_sweep, grow_with_block_winners, top_base_seeds

ap = argparse.ArgumentParser()
ap.add_argument("--sweep-csv", default="/workspace/subbit-work/sl/seed_sweep.csv")
args = ap.parse_args()
OUT = ROOT / "catalogs"
OUT.mkdir(exist_ok=True)

p = cached_model("mlp_mnist", nn.MLP([784, 256, 128, 10]), lambda: None)
names = ["W0", "W1", "W2"]
WIN = {32: ("0.53", 1587), 64: ("0.28", 117), 256: ("0.09", 407)}
for block, (setting, win) in WIN.items():
    # 1. proven codebooks: the top base seeds of the sweep
    c = build_from_sweep(args.sweep_csv, setting, block, top=10, task=learn.TASK_MNIST)
    c.save(OUT / f"proven_codebooks_block{block}.json")
    # 2. seeded libraries: first L rows of the winning base seed's codebook
    for L in (16, 256, 4096):
        s = learn.seeded_library(block, L, win, 12, task=learn.TASK_MNIST,
                                 source="fitzyracing1/subbit-seeds (winning base_seed)")
        s.save(OUT / f"seeded_block{block}_L{L}.json")
    # 3. per-block winners of the winning base seed, most-used first
    w = learn.seeded_library(block, 0, win)
    grow_with_block_winners(w, [p[n] for n in names], win, 12, limit=None, task=learn.TASK_MNIST,
                            source="per-block winners, MNIST MLP encoded with the winning base_seed")
    w.meta["kind"] = "per-block winners"
    w.save(OUT / f"block_winners_block{block}.json")
    # 4. learned libraries
    for L in (16, 256, 4096):
        k = learn.learned_library([p[n] for n in names], block, L, seed=0, task=learn.TASK_MNIST,
                                  source="sign-invariant spherical k-means on trained MNIST MLP blocks")
        k.save(OUT / f"learned_block{block}_L{L}.json")
    print(block, "codebooks", len(c), "winners", len(w))
