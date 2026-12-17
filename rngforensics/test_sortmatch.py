"""Tests for sortmatch.py. Needs no library file: builds a small one (20 seeds).

  finds     sorted, shuffled, reversed, strided, deep and log-form generated columns, at the right draw
  mixed     a few round numbers among long ones: still found wherever they sit, and unrelated columns do not
            send a flood of windows to the slow fit (one round value used to loosen the test for all)
  repeats   settled without a search only where one run of draws could not repeat a value that often; coarse
            generated columns, which do repeat values, are never settled that way
  quiet     real-shaped columns, including ones already sorted and smooth, are never flagged
  honesty   (rule:chance-from-similar-series) sorted columns of several shapes against fresh random windows:
            fits may not turn up more often than the bound predicts

usage: python3 -I test_sortmatch.py [windows] [another sortmatch.py]      Exits 1 on any failure.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.special import ndtri

import matcher
import seedlib
import sortmatch

if len(sys.argv) > 2:
    import importlib.util
    spec = importlib.util.spec_from_file_location("other_sortmatch", sys.argv[2])
    sortmatch = sys.modules["other_sortmatch"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sortmatch)

bad = 0


def report(ok, text):
    global bad
    bad += not ok
    print(("ok   " if ok else "FAIL ") + text, flush=True)


def tol(x, d):
    return np.full(x.size, 0.5 * 10.0 ** -d)


def finds(S, g):
    normal, uniform = "numpy.RandomState.randn", "numpy.default_rng.random"
    w = lambda name, seed, off, n, st=1: seedlib.stream(name, seed, off + n * st)[off:off + n * st:st]
    cases = [("sorted, 4 decimals, n=30", np.sort(np.round(5 + 2 * w(normal, 7, 100, 30), 4)), 4, (normal, 7, 100, 1)),
             ("shuffled, 6 decimals, n=12", g.permutation(np.round(1 + .3 * w(uniform, 3, 40, 12), 6)), 6, (uniform, 3, 40, 1)),
             ("descending, negative b, n=50", np.sort(np.round(9 - 4 * w(normal, 11, 0, 50), 5))[::-1], 5, (normal, 11, 0, 1)),
             ("sorted, every third draw, n=20", np.sort(np.round(w(normal, 2, 31, 20, 3), 6)), 6, (normal, 2, 31, 3)),
             ("sorted, deep in the stream, n=200", np.sort(np.round(w(normal, 42, 20000, 200), 6)), 6, (normal, 42, 20000, 1))]
    for label, x, d, want in cases:
        m = sortmatch.match_sorted(x, tol(x, d), S)
        got = (m.stream, m.seed, m.offset, m.stride)
        report(m.flagged and got == want, f"finds   {label}: {got}, strength {m.strength:.1f}")
    x = np.exp(.5 * w(normal, 5, 10, 40)); pub = np.round(np.sort(x), 7)
    m = sortmatch.match_sorted(np.log(pub), .5e-7 / pub, S)
    report(m.flagged and (m.seed, m.offset) == (5, 10), f"finds   sorted log-normal, n=40: {(m.stream, m.seed, m.offset)}, strength {m.strength:.1f}")
    x = np.sort(np.round(w(normal, 7, 100, 15), 1))
    m = sortmatch.match_sorted(x, tol(x, 1), S)
    report(not m.testable and not m.flagged, f"says    1 decimal, n=15 could not be tested (best possible {m.best_possible:.1f})")


def mixed(S, g):
    """Values keep 9 decimals; some read as rounded to 0.1 or 1, as 3 or 2.5 do in a spreadsheet."""
    found = 0
    for k in range(40):
        n, seed, off = int(g.choice([12, 25, 60])), int(g.integers(20)), int(g.integers(0, 1500))
        x = np.round(5 + 2 * seedlib.stream("numpy.RandomState.randn", seed, off + n)[off:], 9)
        h = tol(x, 9); order = np.argsort(x)
        where = [order[:1], order[-1:], order[[0, -1]], g.choice(n, 3, replace=False)][k % 4]
        h[where] = g.choice([0.05, 0.5], where.size)
        mix = g.permutation(n); m = sortmatch.match_sorted(x[mix], h[mix], S)
        found += m.flagged and (m.seed, m.offset) == (seed, off)
    report(found == 40, f"mixed   {found} of 40 shuffled columns with round values found at the right draw")
    fits, real = [0], sortmatch.fit_sorted

    def counted(*a):
        fits[0] += 1
        if fits[0] > 5000:
            raise OverflowError
        return real(*a)
    sortmatch.fit_sorted = counted
    try:
        for doses in (np.arange(1.0, 16), np.r_[1.0, 1 + np.cumsum(g.random(11))]):
            h = tol(doses, 12); h[0] = 0.5; h[-1] = 0.5
            sortmatch.match_sorted(doses, h, S)
    except OverflowError:
        pass
    sortmatch.fit_sorted = real
    report(fits[0] <= 5000, f"mixed   unrelated columns with round end values: {fits[0]} windows reached the slow fit (at most 5000)")


def repeats(S, g):
    wrong = many = 0
    for k in range(600):
        n, d = int(g.choice([10, 30, 100, 1000, 5000])), int(g.integers(0, 5))
        x = np.sort(np.round([g.standard_normal, g.random, g.standard_exponential][k % 3](n), d))
        if np.unique(x).size >= 3:
            many += np.unique(x).size < n; wrong += sortmatch.repeats_rule_out(x, tol(x, d), 1)
    report(wrong == 0 and many > 200, f"repeats {wrong} of {many} generated columns with repeated values ruled out (must be 0)")
    x = np.sort(np.r_[np.repeat([0.0, 2.08155555555556, 4.30377777777778], [300, 40, 10]), g.random(5)])
    report(sortmatch.repeats_rule_out(x, tol(x, 14), S.windows(x.size)), "repeats 40 copies of one 15-digit value are ruled out")


def quiet(S, g):
    flagged = tested = 0
    for k in range(60):
        n = int(g.choice([10, 20, 40, 80, 150])); q = (np.arange(n) + .5) / n
        x = [g.standard_normal(n), ndtri(q), q * 3, ndtri(q) + .01 * g.standard_normal(n), g.lognormal(0, 1, n),
             np.r_[np.zeros(n // 2), g.random(n - n // 2)]][k % 6]
        x = np.round(np.sort(x), 6); m = sortmatch.match_sorted(x, tol(x, 6), S)
        flagged += m.flagged; tested += m.testable
    report(flagged == 0 and tested > 30, f"quiet   {flagged} of {tested} testable unrelated columns flagged (60 tried)")


def honesty(g, n_windows):
    worst, cells, seen, failed = 0.0, 0, 0, []
    for gen, draw in (("normal", g.standard_normal), ("uniform", g.random)):
        for n in (4, 5, 6, 8):
            W = np.sort(draw((n_windows, n)), axis=1); q = (np.arange(n) + .5) / n
            for shape, x in (("normal sample", g.standard_normal(n)), ("ideal normal", ndtri(q)), ("even", q),
                             ("heavy tail", np.exp(1.5 * g.standard_normal(n))), ("two groups", np.r_[g.random(n // 2), 5 + g.random(n - n // 2)])):
                x = np.sort(x)
                for levels in (8, 16, 32, 64, 128):
                    step = (x[-1] - x[0]) / levels; xr = np.round(x / step) * step
                    if np.unique(xr).size < 3:
                        continue
                    h = np.full(n, step / 2)
                    line = xr[0] + (xr[-1] - xr[0]) * (W - W[:, :1]) / (W[:, -1:] - W[:, :1])
                    near = np.flatnonzero(np.abs(line - xr).max(1) <= 2 * h[0] * (1 + 1e-9))
                    # one direction, one window: take the factor 2 for both directions back out
                    claims = [-sortmatch.strength(h, xr.std(), n, 1) + math.log10(2)]
                    if claims[0] > -0.5:
                        continue                          # the bound promises next to nothing here
                    if near.size > 4000:
                        share = near.size / 4000; near = g.choice(near, 4000, replace=False)
                    else:
                        share = 1.0
                    fits = sum(sortmatch.fit_sorted(xr, h, W[k]) is not None for k in near) * share
                    cells += 1; seen += fits
                    allowed = n_windows * 10 ** claims[0]
                    if fits >= 5:
                        worst = max(worst, fits / allowed)
                    if fits >= 5 and fits > allowed + 3 * math.sqrt(allowed):
                        failed.append(f"{gen} {shape} n={n} levels={levels}: {fits:.0f} seen, {allowed:.0f} allowed")
    for f in failed:
        print("     ", f)
    report(not failed and seen > 100, f"honesty {cells - len(failed)} of {cells} cases honest ({seen:.0f} chance fits seen; "
           f"nearest to the bound: {worst:.2f} of it)")


if __name__ == "__main__":
    g = np.random.default_rng(20261215)
    names = ["numpy.RandomState.randn", "numpy.default_rng.random"]
    data = np.array([[seedlib.stream(nm, s) for s in range(20)] for nm in names])
    S = sortmatch.Streams(names, data, sortmatch._deep_rows(names))
    finds(S, g); mixed(S, g); repeats(S, g); quiet(S, g); honesty(g, int(sys.argv[1]) if len(sys.argv) > 1 else 200000)
    print("ALL PASS" if not bad else f"{bad} FAILED")
    sys.exit(bad > 0)
