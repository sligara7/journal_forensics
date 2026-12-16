"""Calibration of the RNG matcher's chance estimate (rule:chance-from-similar-series).

Columns NOT made from a stream, in the shapes real data takes, are fitted to fresh random windows
that belong to no seed, through the matcher's own decision code. Every match is therefore false.

  1. No column may be flagged, with the search size of a real scan (1e8 windows).
  2. The score must be honest: matches claimed to have chance <= t may turn up in at most a share t
     of the windows. MIN_K is lowered here, because chance fits only happen often enough to count
     in short, coarse columns.

Why it exists: on 2026-12-15 three columns of the mRNA paper's Fig. 2 were flagged (strength 11-36)
on a multiplier of 1e-21. Two errors in the score: it credited the stream with spread the stream did
not explain (repeated values, outliers), and it charged the two values that fix a and b at the
average precision, so in a column of mixed precision those two counted as evidence.

usage: python3 -I test_matcher_calibration.py [path/to/another/matcher.py]
Needs no seed library; about a minute. Exits 1 on any failure.
"""
import importlib.util
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    spec = importlib.util.spec_from_file_location("matcher_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class Windows:
    """Stands in for the library index: window number `seed` of a table of fresh random numbers."""
    source = "fresh"

    def __init__(self, table):
        self.table = table

    def window(self, si, seed, off, stride, n):
        return self.table[seed][:n]


def strengths(M, cells, n_windows, searched):
    x = np.array(cells, float)
    table = np.random.default_rng(4242).standard_normal((n_windows, x.size))
    h = np.maximum(M.infer_steps([repr(v) for v in cells]) / 2, 8 * M.EPS * np.maximum(1.0, np.abs(x)))
    out = []
    for i in range(n_windows):
        m = M._evaluate(x, h, [(0.96, 0, i, 0, 1)], Windows(table), ["fresh"], searched, None)
        out.append(m.strength if m else 0.0)
    return np.array(out)


def flag_cases(g):
    fine = lambda k: [float(v) for v in 0.05 * g.random(k)]
    yield "zeros + one fine value repeated 5 times", [0] * 12 + [3.28601472134595e-05] * 5 + fine(7)
    yield "detection limit in 60% of cells", [0.005] * 15 + [round(float(v), 3) for v in g.lognormal(0, 1, 9)]
    yield "plateau", [round(float(v), 3) for v in np.linspace(0, 0.9, 9)] + [1.234] * 15
    yield "zeros + distinct fine values", [0] * 17 + fine(7)
    yield "tight cluster + far values", ([round(float(100 + v), 0) for v in 1.5 * g.standard_normal(16)]
                                         + [round(float(v), 0) for v in 1e4 * g.random(8)])
    yield "small counts", [int(v) for v in g.integers(0, 6, 24)]


def honesty_cases(g):
    r0 = lambda a: [round(float(v), 0) for v in a]
    yield "independent", r0(1.5 * g.standard_normal(7))
    yield "trend", r0(np.linspace(0, 6, 7) + 0.5 * g.standard_normal(7))
    yield "two groups", r0(np.r_[g.standard_normal(4), 8 + g.standard_normal(3)])
    yield "one outlier", r0(np.r_[1.5 * g.standard_normal(7), 60])
    yield "mixed decimals", [0, 1, 2, 1, 0.53, 1.27, 0.9, 1.4]
    yield "zeros + fine values", [0, 0, 0, 0, 0, 0.31, 0.872, 0.1234]
    yield "repeated value", [0.5] * 5 + [0.1, 0.9, 1.3]


def main(path):
    M, bad = load(path), 0
    for name, cells in flag_cases(np.random.default_rng(77)):
        st = strengths(M, cells, 150, 1e8)
        n = int((st >= M.FLAG_STRENGTH).sum())
        bad += n > 0
        print(f"{'FAIL' if n else 'ok  '} flags   {name}: {n} of 150 (strongest {st.max():.1f})")
    M.MIN_K = 3
    n_windows = 1500
    for name, cells in honesty_cases(np.random.default_rng(3)):
        st = strengths(M, cells, n_windows, 1)
        worst = 0.0
        for t in np.unique(st[st > 0]):
            hits, allowed = int((st >= t).sum()), n_windows * 10.0 ** -t
            if hits >= 5 and hits > allowed + 3 * math.sqrt(allowed):   # beyond counting noise
                worst = max(worst, hits / allowed)
        bad += worst > 0
        print(f"{'FAIL' if worst else 'ok  '} honesty {name}: {int((st > 0).sum())} claims in {n_windows}"
              + (f", up to {worst:.1f} times as common as claimed" if worst else ""))
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "matcher.py")))
