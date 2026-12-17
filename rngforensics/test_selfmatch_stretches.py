"""Pins the false copies found by the publisher screen on 2026-12-16 (Hoijman Fig. 2c, 2f).

Cause: a stretch was scored against how far apart whole columns of the sheet sit, though the stretch itself
barely moved or simply counted up. Track numbers (1, 1, 1, 2, 2 ...) "matched" positions at 1 in 10^15, and a
list of bins matched the same list shifted by one row.

Tables here hold unrelated columns of the kinds tracking and dose sheets have, so every flag is false; and copies
planted in the same tables must still be found.

usage: python3 -I test_selfmatch_stretches.py [another selfmatch.py]      Exits 1 on any failure.
"""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import selfmatch

if len(sys.argv) > 1:
    spec = importlib.util.spec_from_file_location("other_selfmatch", sys.argv[1])
    selfmatch = sys.modules["other_selfmatch"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selfmatch)


def walk(g, n, track, pixel):
    """Positions that start at 0 on each track and move a pixel or so a step, in whole pixels."""
    x = np.zeros(n)
    for t in np.unique(track):
        i = track == t
        x[i] = np.r_[0, np.cumsum(np.round(g.normal(0, g.choice([.6, 3]), i.sum() - 1)))] * pixel
    return np.round(x, 3)


def table(g, kind):
    """(columns, rounding steps) of one sheet of unrelated columns."""
    n = int(g.choice([60, 120]))
    if kind == "tracks":
        a, b = (np.sort(g.integers(1, n // 12, n)).astype(float) for _ in range(2))
        cols, steps = [a, walk(g, n, a, .292), walk(g, n, a, .389), b, walk(g, n, b, .292), walk(g, n, b, .292)], [1, .001, .001, 1, .001, .001]
    elif kind == "counters":
        bins = lambda: np.r_[20.0, np.arange(1.0, 26), g.integers(0, 30, 20)]
        cols, steps = [bins(), g.integers(0, 60, 46).astype(float), bins(), np.round(g.gamma(2, 9, 46), 2)], [1, 1, 1, .01]
    elif kind == "smooth":
        n = 60
        t = np.linspace(0, 1, n)
        cols = [np.round(g.uniform(5, 50) * np.exp(-((t - g.uniform(0, 1)) / g.uniform(.1, .5)) ** 2) + g.normal(0, .05, n), 1) for _ in range(6)]
        steps = [.1] * 6
    else:
        n = 60
        cols, steps = [np.round(np.cumsum(g.normal(0, g.uniform(.02, 1), n)), 2) for _ in range(6)], [.01] * 6
    return np.column_stack(cols), steps


def main():
    bad = 0
    for kind in ("tracks", "counters", "smooth", "drift"):
        flags, hit, worst = 0, 0, 0.0
        for k in range(6):
            T, steps = table(np.random.default_rng([16, k, len(kind)]), kind)
            # two counter lists are the same numbers; that they count is the only thing they share
            f = [c for c in selfmatch.find_copies(T, steps) if c.flagged]
            flags += len(f); worst = max([worst] + [c.strength for c in f])
        for k in range(6):
            g = np.random.default_rng([17, k, len(kind)])
            T, steps = table(g, kind)
            v = np.round(np.cumsum(g.normal(0, 1, 40)) + g.normal(0, 1, 40), 3)      # 40 values, 30 of them copied
            T = np.column_stack([T, np.full((T.shape[0], 2), np.nan)])
            T[:40, -2] = v; T[5:35, -1] = np.round(2 * v[:30] + 1, 3)
            p = (T.shape[1] - 2, T.shape[1] - 1)
            hit += any(c.flagged and (c.source_col, c.copy_col) == p and c.length >= 30 for c in selfmatch.find_copies(T, steps + [.001, .001]))
        ok = flags == 0 and hit == 6
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {kind:9s} {flags} false copies in 6 sheets (strongest {worst:.1f}); {hit} of 6 planted copies found", flush=True)
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return bad


if __name__ == "__main__":
    sys.exit(main() > 0)
