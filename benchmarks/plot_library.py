"""Plot results/library_amortized.png: amortized bits/weight vs number of models sharing the library."""
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS

NS = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000])
STYLE = {"plain-subbit": ("k", "--"), "lib-seeded": ("tab:blue", "-"),
         "lib-learned": ("tab:red", "-"), "lib-winners": ("tab:green", "-")}

fig, axs = plt.subplots(2, 3, figsize=(15, 8))
for row, task in enumerate(["mnist", "charlm"]):
    rows = list(csv.DictReader(open(RESULTS / f"library_{task}.csv")))
    for col, block in enumerate([32, 64, 256]):
        ax = axs[row][col]
        for r in rows:
            if int(r["block"]) != block or r["method"] == "plain-subbit-b0":
                continue
            m = float(r["per_model_bpw"])
            lib = int(r["library_bits"])
            total_params = None
            # amortized = per-model + library/N/params; recover params from N=1 column
            a1 = float(r["amortized_bpw_N1"])
            params = lib / (a1 - m) if a1 > m else None
            y = m + (lib / NS / params if params else np.zeros_like(NS, dtype=float))
            c, ls = STYLE[r["method"]]
            lab = r["method"] + (f" L={r['library_size']}" if r["library_size"] else "")
            ax.plot(NS, y, ls, color=c, marker="o", ms=3, label=lab, alpha=0.85)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{task}, block {block}")
        ax.set_xlabel("models sharing the library (N)")
        ax.set_ylabel("amortized bits / weight")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(RESULTS / "library_amortized.png", dpi=110)
print("wrote", RESULTS / "library_amortized.png")
