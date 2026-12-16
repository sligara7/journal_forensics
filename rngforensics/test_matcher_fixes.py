"""Pins the class found on 2026-12-15 (fact:matcher-misses-matlab-cases-2026-12-15):
the matcher assumed a whole column is one clean affine image of an EARLY window,
rounded to ONE step. Each test breaks one of those assumptions, in the way the
real cases did, and requires a flagged match on the right source.

  T1 mixed precision: decimal parts of MATLAB rand seed 0 draws 512-523, each value
     carrying its own number of decimals (9-13), as in the sleep paper's Fig. 4c
  T2 deep in the stream: log-normal values from MATLAB randn seed 0 at draw 20,000,
     as in the mRNA nanoparticle Fig. 2 (draws 5,983-32,490)
  T3 partly edited: 30 scaled NumPy randn values (seed 7, draw 100) with two altered
  T0 negative control: real-looking values from a seed outside the library: no flag

Run: python3 -I test_matcher_fixes.py   (exit 1 if any test fails)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import matcher
import seedlib

NAMES, DATA = seedlib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seedlib.npz"))
INDEX = matcher.Index(DATA)
DEEP = matcher.DeepIndex() if hasattr(matcher, "DeepIndex") else None


def run(x, texts):
    steps = matcher.infer_steps(texts) if hasattr(matcher, "infer_steps") else matcher.infer_step(texts)
    kw = {"deep": DEEP} if DEEP is not None else {}
    return matcher.match(x, steps, NAMES, DATA, INDEX, **kw)


def check(label, m, stream=None, seed=None, offset=None, want_flag=True):
    ok = bool(m and m.flagged) == want_flag
    if ok and want_flag:
        ok = (str(m.stream), m.seed, m.offset) == (stream, seed, offset)
    print(f"{'ok  ' if ok else 'FAIL'} {label}: {m if m is None else (str(m.stream), m.seed, m.offset, round(m.strength, 1), m.flagged, getattr(m, 'k', None))}")
    return ok


def main():
    rng = np.random.default_rng(1)
    results = []

    # T1: the real failing column: Gulati et al., Nature Neurosci 2014, Fig. 4c Source Data
    # (41593_2014_BFnn3759_MOESM38_ESM.xlsx, sheet 4c, column A), 12 values as published.
    # Decimal parts = MATLAB rand seed 0 draws 512-523; values carry 9-13 decimals; one
    # (draw 518) differs by 0.5. A synthetic version did NOT reproduce the failure, so the
    # published values are the fixture.
    vals = [143.543885934, 212.72104662058, 41.5224953057771, 59.9937046241209,
            143.2186766324, 66.1057982732502, 37.6096974645232, 83.0635913709751,
            114.404579995858, 32.4483729120665, 89.3658161768382, 93.7635046408488]
    texts = [repr(v) for v in vals]
    frac = np.array(vals) - np.floor(vals)
    results.append(check("T1 sleep Fig 4c (mixed precision + one edit)", run(frac, texts), "MATLAB.rand", 0, 512))

    # T2: log-normal from MATLAB randn seed 0, draws 20000-20079, rounded to 4 decimals; test the logs
    z = seedlib.stream("MATLAB.randn", 0, 20080)[20000:20080] if "MATLAB.randn" in seedlib.STREAMS else None
    if z is None:
        print("skip T2: MATLAB.randn not available"); results.append(False)
    else:
        v = np.round(np.exp(1.5 + 0.4 * z), 4)
        # log-space tolerance per value: half-step / value
        texts = [repr(float(t)) for t in v]
        m = None
        if hasattr(matcher, "infer_steps"):
            steps = matcher.infer_steps(texts) / v
            m = matcher.match(np.log(v), steps, NAMES, DATA, INDEX, deep=DEEP)
        else:
            m = matcher.match(np.log(v), 1e-4 / v.min(), NAMES, DATA, INDEX)
        results.append(check("T2 deep stream", m, "MATLAB.randn", 0, 20000))

    # T3: 30 values of 3 + 2*randn (NumPy legacy, seed 7, draws 100-129), 3 decimals, two edited
    w = seedlib.stream("numpy.RandomState.randn", 7, 200)[100:130]
    x = np.round(3 + 2 * w, 3); x[5] += 0.5; x[17] -= 3.0
    results.append(check("T3 two edited values", run(x, [repr(float(t)) for t in x]),
                         "numpy.RandomState.randn", 7, 100))

    # T0: unrelated real-looking data
    u = np.round(5 + 1.3 * np.random.default_rng(10 ** 7 + 99).standard_normal(30), 3)
    results.append(check("T0 unrelated data", run(u, [repr(float(t)) for t in u]), want_flag=False))

    print("ALL PASS" if all(results) else "FAILURES")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
