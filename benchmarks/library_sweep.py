"""Library coding vs plain subbit, at library sizes 16 / 256 / 4096.

Settings are subbit-seeds' three: block 32 (0.53 bits/weight, winner base_seed 1587),
block 64 (0.28, winner 117) and block 256 (0.09, winner 407).  Scale bits = 4.
Methods:
  plain-subbit      searched 12-bit seed per block, winning base seed   (12 + 4 bits/block)
  plain-subbit-b0   same, base seed 0 (subbit's published default)
  lib-seeded        per-block index into the first L rows of the winning base seed's codebook
  lib-learned       per-block index into L k-means centroids fitted on the trained blocks
  lib-winners       per-block index into the L most-used per-block winners (MNIST only)
Every method then fine-tunes only the scales and biases (600 steps).
"""
import argparse
import time

import numpy as np

from common import cached_model, write_csv
from subbit import nn as flat
from subbit.data import load_mnist, load_shakespeare
from seedlib import learn, model as lm
from seedlib.build import grow_with_block_winners
from seedlib.catalog import Catalog

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["mnist", "charlm"], required=True)
ap.add_argument("--ft-steps", type=int, default=600)
ap.add_argument("--sizes", default="16,256,4096")
ap.add_argument("--blocks", default="32,64,256")
args = ap.parse_args()

WINNER = {32: 1587, 64: 117, 256: 407}
NS = (1, 10, 100, 1000)

if args.task == "mnist":
    Xtr, ytr, Xte, yte, dname = load_mnist()
    model = flat.MLP([Xtr.shape[1], 256, 128, 10])
    p = cached_model(f"mlp_{dname}", model, lambda: None)
    task_tag = learn.TASK_MNIST
    ev = lambda q: model.evaluate(q, Xte, yte)["acc"]  # noqa: E731
else:
    Xtr, ytr, Xva, yva, V = load_shakespeare(ctx=8)
    Xva, yva = Xva[:50000], yva[:50000]
    model = flat.CharMLP(V, ctx=8, emb=24, hidden=512)
    p = cached_model("charmlp", model, lambda: None)
    task_tag = learn.TASK_CHAR
    ev = lambda q: model.evaluate(q, Xva, yva)["ppl"]  # noqa: E731
names = model.weight_names
TOTAL = sum(v.size for v in p.values())
print(f"{args.task}: fp32 = {ev(p):.4f}", flush=True)

rows = []


def add(block, method, size, bpw_model, lib_bits, post, ft, secs, note=""):
    r = dict(task=args.task, block=block, method=method, library_size=size,
             per_model_bpw=round(bpw_model, 5), library_bits=lib_bits)
    for n in NS:
        r[f"amortized_bpw_N{n}"] = round(bpw_model + lib_bits / n / TOTAL, 5)
    r.update(post=round(post, 4), finetuned=round(ft, 4), secs=round(secs, 1), note=note)
    rows.append(r)
    print(r, flush=True)


for block in [int(b) for b in args.blocks.split(",")]:
    win = WINNER[block]
    for label, bs in (("plain-subbit", win), ("plain-subbit-b0", 0)):
        t = time.time()
        codes, q = flat.compress(model, p, block, 12, 4, 1, bs, search=True)
        rep = flat.bit_report(model, p, codes)
        post = ev(q)
        _, q2 = flat.finetune_scales(model, p, codes, Xtr, ytr, steps=args.ft_steps, lr=3e-3)
        add(block, label, "", rep["bits_per_weight"], 0, post, ev(q2), time.time() - t,
            f"base_seed {bs}")
    for L in [int(s) for s in args.sizes.split(",")]:
        cats = {"lib-seeded": learn.seeded_library(block, L, win, 12, task=task_tag,
                                                   source="fitzyracing1/subbit-seeds")}
        cats["lib-learned"] = learn.learned_library([p[n] for n in names], block, L, seed=0,
                                                    task=task_tag, source="k-means on trained blocks")
        if args.task == "mnist":
            wc = Catalog(block, meta={"kind": "per-block winners"})
            grow_with_block_winners(wc, [p[n] for n in names], win, 12, limit=L, task=task_tag,
                                    source="fitzyracing1/subbit-seeds sweep winner")
            cats["lib-winners"] = wc
        for label, cat in cats.items():
            t = time.time()
            codes, q, lib = lm.compress(model, p, cat, 4)
            rep = lm.bit_report(p, codes, cat.library_bits()["library_bits"], NS)
            post = ev(q)
            _, q2 = lm.finetune_scales(model, p, codes, lib, Xtr, ytr, steps=args.ft_steps,
                                       lr=3e-3)
            add(block, label, len(cat), rep["model_bits_per_weight"], rep["library_bits"], post,
                ev(q2), time.time() - t, f"index bits {cat.index_bits}")
    write_csv(f"library_{args.task}", rows)
