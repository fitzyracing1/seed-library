# seed-library

**A shared, versioned catalog of proven seeds (and learned vectors) for sub-bit weight coding.**

Derived from [fitzyracing1/subbit](https://github.com/fitzyracing1/subbit) (MIT). The proven
seeds come from the base-seed sweep in [fitzyracing1/subbit-seeds](https://github.com/fitzyracing1/subbit-seeds):
`base_seed` 1587 (block 32), 117 (block 64) and 407 (block 256). subbit and subbit-seeds are
unchanged; this repo vendors subbit's numpy codec and models so the comparison runs on equal terms.

## The idea

subbit stores, for every block of a weight matrix, a **12-bit seed** (which of 4,096 random
vectors to use) plus a 4-bit scale. A *seed library* is a shared list of `L` candidate vectors
that is shipped once, like a compression dictionary. Each model then stores, per block, only a
short **index into the library** (`ceil(log2 L)` bits: 4 bits for L=16, 8 for L=256, 12 for
L=4096) plus the same 4-bit scale, and the fp16 biases. After encoding, the indices stay frozen
and only the scales and biases are fine-tuned for 600 steps, as in subbit.

The catch, stated up front: **the information does not disappear, it moves into the library.**
Per-model bits can shrink, but the library carries the real cost, and it is only shared away
when many models use the same library. See [the honest section](#the-honest-part-where-the-information-goes).

## Catalog format

One JSON file per catalog (`catalogs/`), with `format`, `version` (1) and a `content_hash`
(sha256 over the canonical JSON of everything else). `Catalog.load(...).verify()` recomputes it.

Each entry describes one vector of length `block` and is tagged with its block size, task and
the score it achieved:

| kind | what it is | bits to ship it |
|---|---|---|
| `seed` | a PRNG recipe: row `candidate` of subbit's codebook `PCG64([base_seed, stage, block])` | 32 per distinct (base seed, stage) stream, plus `seed_bits` per row index. If a stream's entries are exactly rows 0..n-1 (the "first L rows" seeded library) one 32-bit count replaces the row indices |
| `vector` | an explicit float16 vector (a learned k-means centroid), stored as base64 | `16 * block` per entry |

Plus a 96-bit catalog header. Library kinds built here:

- **seeded** (`lib-seeded`): the first `L` rows of the winning base seed's codebook. Tiny to ship.
- **winners** (`lib-winners`, MNIST only): the `L` most-used *per-block winners* when the MNIST
  MLP is encoded with subbit's searched codec and the winning base seed. The subbit-seeds sweep
  itself only records base seeds, not per-block winners, so these were computed here by
  re-encoding the cached MLP.
- **learned** (`lib-learned`): `L` centroids from sign-invariant spherical k-means fitted on the
  trained blocks of that model (absolute cosine, because scales are signed).

Shipped catalogs: `catalogs/proven_codebooks_block{32,64,256}.json` (top 10 base seeds per
setting), `seeded_*`, `block_winners_*`, `learned_*`. The L=4096 catalogs and the two largest winners catalogs are not committed (they are
up to a few MB of JSON each); rebuild all of them with `benchmarks/build_catalogs.py`.
`seedlib/build.py` has `build_from_sweep` and `grow_with_block_winners`.

## Bit accounting (exact)

```
per-model bits  = sum over blocks of (index bits + 4 scale bits)
                  + fp16 biases + per-tensor headers + one 256-bit catalog hash + 32-bit catalog version
library bits    = catalog header + seed recipes / float16 vectors (table above)

per-model bits/weight   = per-model bits / all parameters
amortized bits/weight   = (per-model bits + library bits / N) / all parameters      N = models sharing the library
```

Plain subbit pays 12 seed bits + 4 scale bits per block and has no library (its codebook comes
from one base seed in its header). At L=4096 a library index is also 12 bits, so the library
model costs the same per model as plain subbit plus a hash; the difference is only in what the
index points at.

## Results

CPU numpy, one codec seed per row, 600 fine-tune steps. Scores are **after** fine-tuning.
MNIST: test accuracy, fp32 = 97.86%, chance 10%. Char-LM: validation perplexity (lower is
better), fp32 = 5.54, letter frequencies only = 28.2.

The three block sizes are subbit-seeds' settings. Plain subbit uses the winning base seed
(1587 / 117 / 407).

### MNIST MLP 784-256-128-10 (235,146 params), accuracy after fine-tuning

| block | method | library size | per-model bits/weight | library bits | amortized N=1 | N=10 | N=100 | N=1000 | accuracy |
|---|---|---|---|---|---|---|---|---|---|
| 32 | plain subbit | – | 0.5284 | 0 | 0.528 | 0.528 | 0.528 | 0.528 | 96.72% |
| 32 | seeded library | 16 | 0.2792 | 160 | 0.280 | 0.279 | 0.279 | 0.279 | 94.65% |
| 32 | learned library | 16 | 0.2792 | 8,288 | 0.314 | 0.283 | 0.280 | 0.279 | 93.71% |
| 32 | winners library | 16 | 0.2792 | 320 | 0.281 | 0.279 | 0.279 | 0.279 | 94.46% |
| 32 | seeded library | 256 | 0.4040 | 160 | 0.405 | 0.404 | 0.404 | 0.404 | 95.67% |
| 32 | learned library | 256 | 0.4040 | 131,168 | 0.962 | 0.460 | 0.410 | 0.405 | 96.60% |
| 32 | winners library | 256 | 0.4040 | 3,200 | 0.418 | 0.405 | 0.404 | 0.404 | 95.84% |
| 32 | seeded library | 4096 | 0.5288 | 160 | 0.530 | 0.529 | 0.529 | 0.529 | 96.57% |
| 32 | learned library | 4096 | 0.5288 | 2,097,248 | 9.448 | 1.421 | 0.618 | 0.538 | 97.99% |
| 32 | winners library | 4064 | 0.5288 | 48,960 | 0.737 | 0.550 | 0.531 | 0.529 | 96.76% |
| 64 | plain subbit | – | 0.2788 | 0 | 0.279 | 0.279 | 0.279 | 0.279 | 94.15% |
| 64 | seeded library | 16 | 0.1545 | 160 | 0.155 | 0.155 | 0.154 | 0.154 | 92.71% |
| 64 | learned library | 16 | 0.1545 | 16,480 | 0.225 | 0.161 | 0.155 | 0.155 | 91.43% |
| 64 | winners library | 16 | 0.1545 | 320 | 0.156 | 0.155 | 0.154 | 0.154 | 92.35% |
| 64 | seeded library | 256 | 0.2168 | 160 | 0.218 | 0.217 | 0.217 | 0.217 | 93.29% |
| 64 | learned library | 256 | 0.2168 | 262,240 | 1.332 | 0.328 | 0.228 | 0.218 | 95.10% |
| 64 | winners library | 256 | 0.2168 | 3,232 | 0.231 | 0.218 | 0.217 | 0.217 | 93.05% |
| 64 | seeded library | 4096 | 0.2792 | 160 | 0.280 | 0.279 | 0.279 | 0.279 | 93.85% |
| 64 | learned library | 4096 | 0.2792 | 4,194,400 | 18.117 | 2.063 | 0.458 | 0.297 | 98.15% |
| 64 | winners library | 2620 | 0.2792 | 31,632 | 0.414 | 0.293 | 0.281 | 0.279 | 93.76% |
| 256 | plain subbit | – | 0.0916 | 0 | 0.092 | 0.092 | 0.092 | 0.092 | 87.64% |
| 256 | seeded library | 16 | 0.0609 | 160 | 0.062 | 0.061 | 0.061 | 0.061 | 83.44% |
| 256 | learned library | 16 | 0.0609 | 65,632 | 0.340 | 0.089 | 0.064 | 0.061 | 76.18% |
| 256 | winners library | 16 | 0.0609 | 320 | 0.062 | 0.061 | 0.061 | 0.061 | 84.78% |
| 256 | seeded library | 256 | 0.0765 | 160 | 0.077 | 0.077 | 0.076 | 0.076 | 85.87% |
| 256 | learned library | 256 | 0.0765 | 1,048,672 | 4.536 | 0.522 | 0.121 | 0.081 | 95.16% |
| 256 | winners library | 256 | 0.0765 | 3,232 | 0.090 | 0.078 | 0.077 | 0.076 | 86.56% |
| 256 | seeded library | 4096 | 0.0921 | 160 | 0.093 | 0.092 | 0.092 | 0.092 | 84.61% |
| 256 | learned library | 4096 | 0.0921 | 16,777,312 | 71.441 | 7.227 | 0.806 | 0.163 | 98.17% |
| 256 | winners library | 815 | 0.0843 | 9,972 | 0.127 | 0.088 | 0.085 | 0.084 | 85.75% |

The "winners" library cannot exceed the number of distinct per-block winners (4,064 / 2,620 / 815),
so its largest size is smaller than 4,096.

### Char-level Shakespeare MLP LM (133,721 params), perplexity after fine-tuning

| block | method | library size | per-model bits/weight | library bits | amortized N=1 | N=10 | N=100 | N=1000 | perplexity |
|---|---|---|---|---|---|---|---|---|---|
| 32 | plain subbit | – | 0.5712 | 0 | 0.571 | 0.571 | 0.571 | 0.571 | 11.19 |
| 32 | seeded library | 16 | 0.3230 | 160 | 0.324 | 0.323 | 0.323 | 0.323 | 11.83 |
| 32 | learned library | 16 | 0.3230 | 8,288 | 0.385 | 0.329 | 0.324 | 0.323 | 13.40 |
| 32 | seeded library | 256 | 0.4475 | 160 | 0.449 | 0.448 | 0.447 | 0.447 | 11.74 |
| 32 | learned library | 256 | 0.4475 | 131,168 | 1.428 | 0.546 | 0.457 | 0.448 | 12.99 |
| 32 | seeded library | 4096 | 0.5719 | 160 | 0.573 | 0.572 | 0.572 | 0.572 | 11.64 |
| 32 | learned library | 4096 | 0.5719 | 2,097,248 | 16.256 | 2.140 | 0.729 | 0.588 | 5.56 |
| 64 | plain subbit | – | 0.3223 | 0 | 0.322 | 0.322 | 0.322 | 0.322 | 13.74 |
| 64 | seeded library | 16 | 0.1986 | 160 | 0.200 | 0.199 | 0.199 | 0.199 | 13.57 |
| 64 | learned library | 16 | 0.1986 | 16,480 | 0.322 | 0.211 | 0.200 | 0.199 | 16.30 |
| 64 | seeded library | 256 | 0.2608 | 160 | 0.262 | 0.261 | 0.261 | 0.261 | 13.66 |
| 64 | learned library | 256 | 0.2608 | 262,240 | 2.222 | 0.457 | 0.280 | 0.263 | 15.43 |
| 64 | seeded library | 4096 | 0.3231 | 160 | 0.324 | 0.323 | 0.323 | 0.323 | 13.24 |
| 64 | learned library | 4096 | 0.3231 | 4,194,400 | 31.690 | 3.460 | 0.637 | 0.354 | 5.50 |
| 256 | plain subbit | – | 0.1357 | 0 | 0.136 | 0.136 | 0.136 | 0.136 | 17.67 |
| 256 | seeded library | 16 | 0.1052 | 160 | 0.106 | 0.105 | 0.105 | 0.105 | 18.19 |
| 256 | learned library | 16 | 0.1052 | 65,632 | 0.596 | 0.154 | 0.110 | 0.106 | 22.50 |
| 256 | seeded library | 256 | 0.1208 | 160 | 0.122 | 0.121 | 0.121 | 0.121 | 17.45 |
| 256 | learned library | 256 | 0.1208 | 1,048,672 | 7.963 | 0.905 | 0.199 | 0.129 | 13.14 |
| 256 | seeded library | 4096 | 0.1364 | 160 | 0.138 | 0.137 | 0.136 | 0.136 | 17.96 |
| 256 | learned library | 4096 | 0.1364 | 16,777,312 | 125.601 | 12.683 | 1.391 | 0.262 | 5.48 |

The char-LM library uses the MNIST-winning base seeds (1587 / 117 / 407); no char-LM seed sweep
exists. The winners library was not run for the char-LM.

![amortized bits per weight vs models sharing the library](results/library_amortized.png)

### What the tables say

1. **Shorter indices cost accuracy when the library is random.** A seeded library of 16 or 256
   vectors cuts per-model bits (e.g. MNIST block 64: 0.279 → 0.155 bits/weight) but loses
   1.4–3 points of accuracy against plain subbit at the same block size, and the gap is not
   closed by fine-tuning. At L=4096 the seeded library is just plain subbit's codebook with a
   12-bit index, so it matches it (96.57% vs 96.72%, 93.85% vs 94.15%).
2. **Per-block winners behave like the seeded library.** Picking the most-used winning
   candidates instead of the first L rows changes little (MNIST block 64, L=256: 93.05% vs 93.29%).
3. **A learned library can be much better per model, and much more expensive overall.** MNIST
   block 64, L=256: learned gets 95.10% at 0.217 per-model bits/weight, better than plain subbit's
   94.15% at 0.279. But the library itself is 262,240 bits (1.1 bits per weight of the model), so
   with one model the total is 1.33 bits/weight. It needs about 18 models sharing it before the
   amortized cost drops to plain subbit's.
4. **The learned L=4096 rows are memorisation, not compression.** For block 64 and 256 there are
   only 3,668 and 917 blocks in the whole MNIST MLP, so a 4,096-entry k-means library contains a
   (unit-normalised, float16) copy of every trained block, plus random extras. Reconstruction
   error is 6% and 5%, and accuracy reaches 98.15% / 98.17%, above fp32's 97.86% (fine-tuning the
   scales can nudge it). The library costs 4.2M and 16.8M bits: 18 and 71 bits per weight for one
   model. The same thing happens for the char-LM (perplexity 5.5, near fp32's 5.54).

## The honest part: where the information goes

A model that is stored as indices into a shared library is only small **if you do not count the
library**. Two kinds of library behave very differently:

- **Seeded libraries are cheap to ship** (160 bits: one base seed, one count, a header) because a
  PRNG regenerates the vectors. They carry no information about the trained model, and they do
  not help: a random library of L vectors is just a smaller random codebook, and the results show
  the accuracy loss that comes with fewer candidates. The proven seeds from subbit-seeds
  (1587, 117, 407) are good *base seeds* for subbit's own 4,096-candidate search; they do not make
  a small library of 16 or 256 vectors good.
- **Learned libraries carry the model's information.** k-means centroids are fitted on the trained
  blocks, so they are a compressed copy of those blocks. When the library has as many entries as
  there are blocks it is essentially the model itself, stored as float16 vectors. That is why the
  per-model index can be short while the total is large.

So "well under 1 bit per weight" for a single model is not achieved by a library unless the
library is shared by many models, and even then only if those models are similar enough to use
the same centroids. With one model, count the library. This is the same Shannon-limit point as in
subbit: what matters is the total information the model holds, not how it is split between a
per-model file and a shared dictionary.

Caveats on the comparison: one codec seed per row, so differences under about 1 point of MNIST
accuracy (or a few tenths of perplexity) are within run-to-run noise. The learned libraries are
fitted on the same trained model they are then used to encode, which is the friendliest possible
case for them; a library fitted on one model and used for another is untested. Small models only
(135K–235K parameters).

## Use it

```bash
pip install -e ".[bench,test]"
pytest -q
```

```python
from seedlib.catalog import Catalog
from seedlib import learn

cat = Catalog.load("catalogs/seeded_block64_L256.json")
assert cat.verify()
print(len(cat), cat.index_bits, cat.library_bits())
```

`seedlib.model.compress(model, params, catalog)` encodes every weight matrix as library indices
plus scales, `seedlib.model.finetune_scales(...)` tunes scales and biases with indices frozen,
and `seedlib.model.bit_report(...)` returns per-model and amortized bits.

### Reproduce

Datasets and the cached trained models are reused from `~/.cache/subbit` and are not stored here.

```bash
cd benchmarks
python library_sweep.py --task mnist
python library_sweep.py --task charlm
python plot_library.py
python build_catalogs.py --sweep-csv /path/to/subbit-seeds/results/seed_sweep.csv
```

## Layout

- `seedlib/catalog.py` – catalog format, content hash, library bit accounting
- `seedlib/codec.py` – per-tensor encoder/decoder using library indices
- `seedlib/learn.py` – seeded and learned (k-means) libraries
- `seedlib/build.py` – build/grow catalogs from sweep CSVs and per-block winners
- `seedlib/model.py` – model-level coding, fine-tuning, bit report
- `subbit/` – vendored from fitzyracing1/subbit (codec, numpy models, data loaders)
- `benchmarks/`, `results/`, `catalogs/`

MIT licensed.
