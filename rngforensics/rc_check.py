"""Root-cause check for the self-match false matches (planted-duplicate test run 1).

Observation reproduced: clean tables (no copies) with noise 0.05 and values
rounded to 1 decimal produce many flagged "copies" under the original chance
formula. This script regenerates such tables and, for every exact fit the
matcher finds, scores it with the ORIGINAL formula (independent values, spread
= the stretch's own SD) and the REVISED one (spread = pair_noise of the table).

Measurements, one per candidate cause:
  E  count inflation: flagged reports vs distinct column pairs per table
  C  look-elsewhere undercount: how far above 6 the false flags sit
  A/B chance model: empirical chance that two DIFFERENT wells fit within
     rounding over a 6-row stretch, vs what each formula predicts
"""
import math
import sys

import numpy as np

import planted_dup_test as pdt
import selfmatch


def old_strength(n, step, sd, comparisons, exact):
    p1 = min(1.0, step / (sd * math.sqrt(2 * math.pi)))
    if p1 >= 1.0:
        return 0.0
    free = 0 if exact else 2
    return max(0.0, -((n - free) * math.log10(p1) + math.log10(max(comparisons, 1))))


def run(noise, decimals, n_tables=10, seed0=500000):
    rep_old = rep_new = 0; pairs_old = 0; excess = []
    emp_trials = emp_fits = 0; pred_old = []; pred_new = []
    for t in range(n_tables):
        rng = np.random.default_rng(seed0 + t)
        table, steps, info, _ = pdt.make_table(rng, "clean", noise=noise, decimals=decimals)
        copies = selfmatch.find_copies(table, steps)
        cols = selfmatch.usable_columns(table, steps)
        nr = table.shape[0]
        comparisons = max(1, len(cols) * (len(cols) - 1) * nr * nr // selfmatch.CHUNK)
        pn = selfmatch.pair_noise({c: table[:, c] for c in cols})
        flagged_pairs = set()
        for c in copies:
            seg = table[c.copy_row:c.copy_row + c.length, c.copy_col]
            so = old_strength(c.length, steps[c.copy_col], float(np.std(seg)), comparisons, c.kind == "exact")
            if so >= 6:
                rep_old += 1; flagged_pairs.add((c.source_col, c.copy_col)); excess.append(so - 6)
            rep_new += c.flagged
        pairs_old += len(flagged_pairs)
        # empirical chance fit: random 6-row stretch of well j vs same rows of a different well i
        half = steps[1] / 2
        for _ in range(400):
            i, j = rng.choice(cols, 2, replace=False)
            s = int(rng.integers(0, nr - 6 + 1))
            x, y = table[s:s + 6, i], table[s:s + 6, j]
            if np.unique(y).size < 3 or np.unique(x).size < 3:
                continue
            a, b, tt, tol, good = selfmatch._fits(x, y, half, half)
            emp_trials += 1; emp_fits += good
            p_old = min(1.0, steps[j] / (np.std(y) * math.sqrt(2 * math.pi)))
            p_new = min(1.0, 2 * tol / (pn * math.sqrt(2 * math.pi))) if np.isfinite(pn) else 0
            pred_old.append(p_old ** 4); pred_new.append(p_new ** 4)
    emp = emp_fits / max(emp_trials, 1)
    print(f"noise={noise} decimals={decimals}: flagged reports old={rep_old} new={rep_new}; "
          f"distinct pairs old={pairs_old}")
    if excess:
        print(f"   C: old false flags sit {np.median(excess):.1f} (median) / {max(excess):.1f} (max) decades above 6")
    print(f"   A/B: empirical 6-row chance fit {emp:.3g} ({emp_fits}/{emp_trials}); "
          f"predicted old {np.mean(pred_old):.2g}, new {np.mean(pred_new):.2g}")


if __name__ == "__main__":
    for noise, dec in [(0.05, 1), (0.3, 1), (0.05, 2), (1.0, 6)]:
        run(noise, dec, int(sys.argv[1]) if len(sys.argv) > 1 else 10)
