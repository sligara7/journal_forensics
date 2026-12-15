"""Planted-seed test (design verification ver:planted-seed-test).

Positives: columns made from a cached stream as a + b*stream[offset::stride][:n],
then rounded. Negatives: real-looking columns drawn from generators/seeds NOT in
the library (default_rng seeds >= 10**7), with the same lengths and rounding.
Measures the share of positives flagged and the false-match rate on negatives.
"""
from __future__ import annotations

import csv
import math
import sys
from multiprocessing import Pool

import numpy as np

import matcher
import seedlib

LENGTHS = [6, 8, 10, 15, 25, 50]
_names = _data = _idx = None


def _init(path):
    global _names, _data, _idx
    _names, _data = seedlib.load(path)
    _idx = matcher.Index(_data)


def make_cases(n_pos, n_neg, rng_seed=20261215, only=None):
    rng = np.random.default_rng(rng_seed)
    names = [s for s in seedlib.STREAMS if not only or s.startswith(only)]
    cases = []
    for i in range(n_pos):
        si = int(rng.integers(len(names))); seed = int(rng.integers(seedlib.N_SEEDS))
        n = int(rng.choice(LENGTHS)); stride = int(rng.integers(1, matcher.MAX_STRIDE + 1))
        off = int(rng.integers(0, 300))
        b = float(10 ** rng.uniform(-2, 2)) * (1 if rng.random() < 0.8 else -1)
        a = float(rng.uniform(-50, 50)) * abs(b)
        ratio = 10 ** rng.uniform(-4, math.log10(0.3))          # rounding step / |b|
        d = int(round(-math.log10(ratio * abs(b))))
        w = seedlib.stream(names[si], seed, off + stride * n + 1)[off: off + stride * (n - 1) + 1: stride]
        x = np.round(a + b * w, d)
        cases.append(dict(kind="planted", n=n, decimals=d, step_over_b=10.0 ** -d / abs(b),
                          true_stream=names[si], true_seed=seed, true_offset=off, true_stride=stride,
                          values=x.tolist()))
    for i in range(n_neg):
        g = np.random.default_rng(10 ** 7 + i)
        n = int(rng.choice(LENGTHS)); b = float(10 ** rng.uniform(-2, 2)); a = float(rng.uniform(-50, 50)) * b
        shape = ["normal", "lognormal", "uniform"][i % 3]
        raw = {"normal": g.standard_normal(n), "lognormal": g.lognormal(0, 0.5, n),
               "uniform": g.random(n)}[shape]
        ratio = 10 ** rng.uniform(-4, math.log10(0.3))
        d = int(round(-math.log10(ratio * b)))
        x = np.round(a + b * raw, d)
        cases.append(dict(kind=f"unrelated-{shape}", n=n, decimals=d, step_over_b=10.0 ** -d / b,
                          true_stream="", true_seed="", true_offset="", true_stride="", values=x.tolist()))
    return cases


def run_one(c):
    x = np.array(c["values"])
    step = 10.0 ** -c["decimals"]
    if np.unique(x).size < 3:
        m = None
    else:
        m = matcher.match(x, step, _names, _data, _idx)
    row = {k: v for k, v in c.items() if k != "values"}
    row.update({f"found_{k}": v for k, v in matcher.as_row(m).items()})
    if c["kind"] == "planted":
        row["correct_source"] = bool(m and m.flagged and m.stream == c["true_stream"]
                                     and m.seed == c["true_seed"] and m.offset == c["true_offset"]
                                     and m.stride == c["true_stride"])
    return row


def main(path="seedlib.npz", n_pos=240, n_neg=240, out="planted_results.csv", only=None, rng_seed=20261215):
    cases = make_cases(int(n_pos), int(n_neg), rng_seed=int(rng_seed), only=only)
    with Pool(2, initializer=_init, initargs=(path,)) as pool:
        rows = []
        for k, row in enumerate(pool.imap_unordered(run_one, cases, chunksize=4), 1):
            rows.append(row)
            if k % 40 == 0:
                print(f"{k}/{len(cases)}", flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, keys); wr.writeheader(); wr.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    # usage: planted_test.py [seedlib.npz] [n_pos] [n_neg] [out.csv] [stream-prefix] [rng_seed]
    main(*sys.argv[1:])
