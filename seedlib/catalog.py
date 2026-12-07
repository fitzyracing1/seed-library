"""Versioned catalog of library entries (a shared compression dictionary for weights).

Two kinds of entry, both describing one vector of length ``block``:

* ``seed``   - a PRNG recipe: subbit's codebook row ``candidate`` of the stream
               ``PCG64([base_seed, stage, block])``.  Storing it costs 32 bits of
               base seed (shared by entries with the same base seed and stage)
               plus ``seed_bits`` bits for the row index.
* ``vector`` - an explicit float16 vector (a learned / k-means centroid).
               Storing it costs ``16 * block`` bits.

A catalog is one JSON file with ``format``, ``version`` and a ``content_hash``
(sha256 over the canonical JSON of everything else).  ``verify`` recomputes it.
"""
from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from subbit.codec import codebook

FORMAT = "seed-library-catalog"
VERSION = 1
BASE_SEED_BITS = 32


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def recipe_key(e: dict):
    """Group key for entries that share one PRNG stream."""
    return (int(e["block"]), int(e["base_seed"]), int(e.get("stage", 0)))


@dataclass
class Catalog:
    block: int
    entries: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    version: int = VERSION

    # ------------------------------------------------------------ entries
    def add_seed(self, base_seed, candidate, seed_bits=12, stage=0, task=None, score=None,
                 source=None, note=None):
        e = {"kind": "seed", "block": int(self.block), "base_seed": int(base_seed),
             "candidate": int(candidate), "seed_bits": int(seed_bits), "stage": int(stage)}
        if not 0 <= int(candidate) < 2 ** int(seed_bits):
            raise ValueError("candidate must be in [0, 2**seed_bits)")
        self._tag(e, task, score, source, note)
        self.entries.append(e)
        return len(self.entries) - 1

    def add_vector(self, vec, task=None, score=None, source=None, note=None):
        v = np.asarray(vec, np.float32).reshape(-1)
        if v.size != self.block:
            raise ValueError(f"vector has {v.size} values, catalog block is {self.block}")
        v16 = v.astype(np.float16)
        # stored as base64 of the little-endian float16 bytes: compact and exact
        e = {"kind": "vector", "block": int(self.block),
             "vector_f16_b64": base64.b64encode(v16.astype("<f2").tobytes()).decode()}
        self._tag(e, task, score, source, note)
        self.entries.append(e)
        return len(self.entries) - 1

    @staticmethod
    def _tag(e, task, score, source, note):
        for k, v in (("task", task), ("score", score), ("source", source), ("note", note)):
            if v is not None:
                e[k] = v

    def __len__(self):
        return len(self.entries)

    @property
    def index_bits(self) -> int:
        """Bits per library index: ceil(log2(L)); 0 when the library has one entry."""
        return int(np.ceil(np.log2(len(self.entries)))) if len(self.entries) > 1 else 0

    def vectors(self) -> np.ndarray:
        """(L, block) float32 matrix of library vectors."""
        out = np.zeros((len(self.entries), self.block), np.float32)
        cache = {}
        for i, e in enumerate(self.entries):
            if int(e["block"]) != self.block:
                raise ValueError("mixed block sizes in one catalog")
            if e["kind"] == "seed":
                key = recipe_key(e) + (int(e["seed_bits"]),)
                if key not in cache:
                    cache[key] = codebook(e["base_seed"], e.get("stage", 0), e["block"],
                                          e["seed_bits"])[0]
                out[i] = cache[key][int(e["candidate"])]
            else:
                raw = base64.b64decode(e["vector_f16_b64"])
                out[i] = np.frombuffer(raw, "<f2").astype(np.float32)
        return out

    # ------------------------------------------------------------ bits
    def library_bits(self) -> dict:
        """Exact bits needed to ship the library so a loader can rebuild every vector."""
        seen = {}
        row_bits = 0
        vec_bits = 0
        n_seed = n_vec = 0
        for e in self.entries:
            if e["kind"] == "seed":
                seen.setdefault(recipe_key(e), []).append(int(e["candidate"]))
                n_seed += 1
            else:
                vec_bits += 16 * int(e["block"])
                n_vec += 1
        group_bits = 0
        row_bits = 0
        for key, rows in seen.items():
            group_bits += BASE_SEED_BITS
            sb = next(int(e["seed_bits"]) for e in self.entries
                      if e["kind"] == "seed" and recipe_key(e) == key)
            if sorted(rows) == list(range(len(rows))):
                row_bits += 32          # "the first n rows of this stream"
            else:
                row_bits += len(rows) * sb
        header = 32 + 32 + 32            # format version, block size, entry count
        total = header + group_bits + row_bits + vec_bits
        return {"entries": len(self.entries), "seed_entries": n_seed, "vector_entries": n_vec,
                "header_bits": header, "stream_bits": group_bits, "row_bits": row_bits,
                "vector_bits": vec_bits, "library_bits": total}

    # ------------------------------------------------------------ io
    def to_dict(self) -> dict:
        body = {"format": FORMAT, "version": self.version, "block": int(self.block),
                "meta": self.meta, "entries": self.entries}
        body["content_hash"] = "sha256:" + hashlib.sha256(_canonical(body)).hexdigest()
        return body

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        return path

    @classmethod
    def load(cls, path) -> "Catalog":
        d = json.loads(Path(path).read_text())
        if d.get("format") != FORMAT:
            raise ValueError("not a seed-library catalog")
        if d.get("version") != VERSION:
            raise ValueError(f"unsupported catalog version {d.get('version')}")
        c = cls(int(d["block"]), d["entries"], d.get("meta", {}), int(d["version"]))
        c._stored_hash = d.get("content_hash")
        return c

    def content_hash(self) -> str:
        return self.to_dict()["content_hash"]

    def verify(self) -> bool:
        stored = getattr(self, "_stored_hash", None)
        return stored is None or stored == self.content_hash()
