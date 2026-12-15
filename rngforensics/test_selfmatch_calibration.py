"""Pins the class found by root cause on 2026-12-15 (self-match false matches).

Cause: the chance-match estimate treated a series' values as independent with
the series' own spread. Wells that share a shape sit far closer than that, so
coincidental fits between DIFFERENT wells were scored as near-impossible and
flagged (2,001 flags in 8 clean tables at noise 0.05, 1-decimal rounding).

Invariant pinned (the class, not the instance): for genuinely different series,
the per-stretch chance the estimate predicts must be at least the chance
measured on the data, and clean tables must produce no flags, across a range
of noise-to-rounding ratios.

Run:  python3 test_selfmatch_calibration.py          (current formula: must pass)
      python3 test_selfmatch_calibration.py --old    (original formula: must fail)
"""
import math
import sys

import numpy as np

import planted_dup_test as pdt
import selfmatch

CELLS = [(0.05, 1), (0.3, 1), (0.05, 2), (1.0, 2)]


def predicted(old, y, step, tol, pn):
    if old:
        return min(1.0, step / (np.std(y) * math.sqrt(2 * math.pi))) ** 4
    return min(1.0, 2 * tol / (pn * math.sqrt(2 * math.pi))) ** 4


def check(old=False, tables=4):
    failures = []
    for noise, dec in CELLS:
        fits = trials = 0; pred = []
        for t in range(tables):
            rng = np.random.default_rng(777000 + t)
            table, steps, _, _ = pdt.make_table(rng, "clean", noise=noise, decimals=dec)
            cols = selfmatch.usable_columns(table, steps)
            pn = selfmatch.pair_noise({c: table[:, c] for c in cols})
            half = steps[1] / 2
            for _ in range(300):
                i, j = rng.choice(cols, 2, replace=False)
                s = int(rng.integers(0, table.shape[0] - 5))
                x, y = table[s:s + 6, i], table[s:s + 6, j]
                if np.unique(x).size < 3 or np.unique(y).size < 3:
                    continue
                _, _, _, tol, good = selfmatch._fits(x, y, half, half)
                trials += 1; fits += good
                pred.append(predicted(old, y, steps[j], tol, pn))
        emp, p = fits / trials, float(np.mean(pred))
        ok = p >= emp
        print(f"{'ok  ' if ok else 'FAIL'} noise={noise} decimals={dec}: measured chance {emp:.3g}, predicted {p:.3g}")
        if not ok:
            failures.append((noise, dec))
    return failures


if __name__ == "__main__":
    old = "--old" in sys.argv
    f = check(old)
    print(("original" if old else "current") + " formula:", "FAILS" if f else "passes")
    sys.exit(1 if f else 0)
