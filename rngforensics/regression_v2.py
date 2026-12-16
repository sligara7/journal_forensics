"""False-match regression for the 2026-12-15 matcher (deep search, chunked screen, k-of-n).

Unrelated columns (seeds outside the library: normal, log-normal, uniform, half zeros,
trending, two groups, zeros with a repeated value, detection limit; mixed lengths and rounding) must not be flagged; planted columns, some with edits or
deep in a default-seed stream, should be.

usage: python3 -I regression_v2.py <seedlib.npz> <n_unrelated> <n_planted> <out.json>
  RNG_WORKERS=n  worker processes (default 1; each holds ~3 GB)
"""
import json
import math
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import matcher
import seedlib

LENGTHS = [8, 10, 15, 25, 50]
_G = {}


def _init(path):
    names, data = seedlib.load(path)
    _G.update(names=names, data=data, idx=matcher.Index(data), deep=matcher.DeepIndex(names))


def case(k, kind, seed):
    rng = np.random.default_rng(seed)
    n = int(rng.choice(LENGTHS))
    b = float(10 ** rng.uniform(-1, 1)); a = float(rng.uniform(-20, 20)) * b
    d = int(rng.integers(1, 7))
    info = {"case": k, "kind": kind, "n": n, "decimals": d}
    if kind == "unrelated":
        g = np.random.default_rng(10 ** 8 + k)
        raw = [g.standard_normal(n), g.lognormal(0, 0.5, n), g.random(n),
               np.where(g.random(n) < 0.5, 0.0, g.random(n)),
               np.linspace(0, 3, n) + 0.2 * g.standard_normal(n),
               np.where(np.arange(n) < n // 2, 0.0, 4.0) + 0.3 * g.standard_normal(n),
               np.where(np.arange(n) % 2 == 0, 0.0, np.where(np.arange(n) % 10 == 1, 0.0123456789, g.random(n))),
               np.where(g.random(n) < 0.6, 0.5, g.lognormal(0, 1, n))][k % 8]
        info["shape"] = ["normal", "log-normal", "uniform", "half zeros", "trend", "two groups",
                         "zeros + repeated value", "detection limit"][k % 8]
        x = np.round(a + b * raw, d)
    else:
        names = list(seedlib.STREAMS)
        name = names[int(rng.integers(len(names)))]
        deep_case = kind == "planted-deep"
        sd = int(rng.choice(matcher.DEEP_SEEDS)) if deep_case else int(rng.integers(1000))
        off = int(rng.integers(3000, 150000)) if deep_case else int(rng.integers(0, 1500))
        w = seedlib.stream(name, sd, off + n)[off:off + n]
        x = np.round(a + b * w, d)
        n_edit = 0
        if kind == "planted-edited" and n >= 10:
            n_edit = max(1, n // 10)
            for i in rng.choice(n, n_edit, replace=False):
                x[i] += float(rng.choice([-1, 1])) * (5 + 20 * rng.random()) * b
        info.update(true=(name, sd, off), edits=n_edit)
    m = matcher.match(x, 10.0 ** -d, _G["names"], _G["data"], _G["idx"], deep=_G["deep"])
    info["flagged"] = bool(m and m.flagged)
    if m:
        info["found"] = (str(m.stream), m.seed, m.offset); info["k"] = m.k; info["strength"] = round(m.strength, 1)
    if kind != "unrelated":
        # MATLAB rand and NumPy's legacy rand give the same numbers: either name is right
        same = [f"{nm} seed {s}" for nm, s in [info["true"][:2]]] + seedlib.same_output(*info["true"][:2])
        info["correct"] = bool(m and m.flagged and f"{m.stream} seed {m.seed}" in same and m.offset == info["true"][2])
    return info


def main(path, n_unrel, n_plant, out):
    jobs = [(k, "unrelated", 5000 + k) for k in range(int(n_unrel))]
    kinds = ["planted", "planted-edited", "planted-deep"]
    jobs += [(10000 + k, kinds[k % 3], 6000 + k) for k in range(int(n_plant))]
    # Each worker holds Index + DeepIndex (~3 GB); two at once were OOM-killed on a 7 GB box.
    workers = int(os.environ.get("RNG_WORKERS", "1"))
    with Pool(workers, initializer=_init, initargs=(path,)) as p:
        rows = p.starmap(case, jobs)
    json.dump(rows, open(out, "w"), indent=1)
    un = [r for r in rows if r["kind"] == "unrelated"]
    print(f"unrelated: {sum(r['flagged'] for r in un)}/{len(un)} flagged (false matches); "
          f"max strength {max((r.get('strength', 0) for r in un), default=0)}")
    for kd in kinds:
        rs = [r for r in rows if r["kind"] == kd]
        if rs:
            print(f"{kd}: {sum(r['correct'] for r in rs)}/{len(rs)} flagged with the right source")


if __name__ == "__main__":
    main(*sys.argv[1:5])
