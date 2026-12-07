import json

import numpy as np
import pytest

from seedlib.catalog import Catalog
from seedlib import learn, model as lm
from seedlib.codec import encode, decode
from seedlib.build import build_from_sweep, grow_with_block_winners
from subbit.nn import MLP, train


def test_catalog_roundtrip_hash_and_tamper(tmp_path):
    c = learn.seeded_library(16, 8, 117)
    path = tmp_path / "c.json"
    c.save(path)
    d = Catalog.load(path)
    assert d.verify() and len(d) == 8 and d.index_bits == 3
    assert np.array_equal(c.vectors(), d.vectors())
    raw = json.loads(path.read_text())
    raw["entries"][0]["candidate"] = 5
    path.write_text(json.dumps(raw))
    assert not Catalog.load(path).verify()


def test_seeded_library_bits_are_tiny_and_prefix():
    for L in (16, 256, 4096):
        b = learn.seeded_library(64, L, 117).library_bits()
        assert b["library_bits"] == 96 + 32 + 32


def test_learned_library_bits_count_float16_vectors():
    rng = np.random.default_rng(0)
    t = rng.standard_normal((50, 32)).astype(np.float32)
    c = learn.learned_library([t], 32, 10, iters=3)
    assert c.library_bits()["vector_bits"] == 10 * 16 * 32
    assert c.library_bits()["library_bits"] == 96 + 10 * 16 * 32


def test_winner_entries_cost_row_indices():
    c = Catalog(64)
    c.add_seed(117, 5)
    c.add_seed(117, 900)
    assert c.library_bits()["row_bits"] == 2 * 12


def test_index_bits():
    for L, bits in ((1, 0), (2, 1), (16, 4), (256, 8), (4096, 12), (3, 2)):
        c = Catalog(8)
        for i in range(L):
            c.add_seed(1, i, 12)
        assert c.index_bits == bits


def test_encode_decode_with_full_codebook_matches_subbit_search():
    from subbit.codec import encode as se, decode as sd
    rng = np.random.default_rng(1)
    w = rng.standard_normal((40, 64)).astype(np.float32)
    cat = learn.seeded_library(64, 4096, 117, 12)
    lib = cat.vectors()
    c = encode(w, lib, 64, 4)
    s = se(w, 64, 12, 4, 1, 117)
    assert np.allclose(decode(c, lib), sd(s), atol=1e-5)


def test_bit_accounting_exact():
    rng = np.random.default_rng(2)
    w = rng.standard_normal((64, 64)).astype(np.float32)
    cat = learn.seeded_library(64, 256, 117)
    c = encode(w, cat.vectors(), 64, 4, cat.index_bits)
    assert c.nblocks == 64
    assert c.payload_bits() == 64 * (8 + 4)


def _toy():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 32)).astype(np.float32)
    y = (X[:, :4].sum(1) > 0).astype(np.int64) + 2 * (X[:, 4:8].sum(1) > 0)
    m = MLP([32, 64, 4])
    p = train(m, m.init(0), X[:1500], y[:1500], steps=600, batch=128, lr=3e-3)
    return m, p, X, y


def test_model_compress_finetune_and_amortized():
    m, p, X, y = _toy()
    cat = learn.seeded_library(16, 64, 117)
    codes, q, lib = lm.compress(m, p, cat, 4)
    rep = lm.bit_report(p, codes, cat.library_bits()["library_bits"])
    assert rep["amortized_bpw_N1"] > rep["amortized_bpw_N1000"]
    assert abs(rep["amortized_bpw_N1000"] - rep["model_bits_per_weight"]) < 1e-3
    _, q2 = lm.finetune_scales(m, p, codes, lib, X[:1500], y[:1500], steps=200, lr=5e-3)
    assert m.evaluate(q2, X[1500:], y[1500:])["acc"] > 0.4   # chance 0.25


def test_build_from_sweep_and_grow(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text("setting,block,seed_bits,scale_bits,stages,searched,base_seed,bits_per_weight,"
                   "stored_bits,acc_post,acc_finetuned,ft_steps,secs\n"
                   "0.28,64,12,4,1,True,117,0.28,1,0.3,0.9469,600,1\n"
                   "0.28,64,12,4,1,True,5,0.28,1,0.3,0.90,600,1\n")
    c = build_from_sweep(csv, "0.28", 64, top=2)
    assert [e["base_seed"] for e in c.entries] == [117, 5]
    assert c.entries[0]["score"]["value"] == 0.9469
    t = np.random.default_rng(0).standard_normal((64, 64)).astype(np.float32)
    n = grow_with_block_winners(c, [t], 117, limit=10)
    assert n > 0 and len(c) == 2 + n
