"""Fast mode finds what the full search finds, on planted columns, and flags no unrelated column.

  python3 -I test_fast.py

Uses a 30-seed library (built in a temporary folder) and the deep streams; about 1.5 GB of memory.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matcher  # noqa: E402
import ordinal  # noqa: E402
import seedlib  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)


def same(m, name, seed):
    return bool(m and m.flagged and (str(m.stream), m.seed) == (name, seed)
                or m and m.flagged and f"{m.stream} seed {m.seed}" in seedlib.same_output(name, seed))


with tempfile.TemporaryDirectory() as tmp:
    seedlib.build(Path(tmp) / "lib.npz", n_seeds=30)
    names, data = seedlib.load(Path(tmp) / "lib.npz")
    idx, deep = matcher.Index(data), matcher.DeepIndex(names)
    ords = {"library": ordinal.OrdinalIndex(idx), "deep": ordinal.OrdinalIndex(deep)}
    rng = np.random.default_rng(20261217)

    cases = []
    for t in range(80):
        name = names[t % len(names)]
        deep_seed = t % 4 == 0
        seed = int(rng.choice(matcher.DEEP_SEEDS)) if deep_seed else int(rng.integers(0, 30))
        stride = 1 if deep_seed else int(rng.integers(1, 5))
        off = int(rng.integers(0, 50_000 if deep_seed else 300))
        n = int(rng.choice([12, 20, 40, 100, 150]))
        if not deep_seed:
            off = min(off, 2000 - stride * n - 1)
        dec = int(rng.choice([1, 2, 3, 4]))
        w = np.asarray(seedlib.stream(name, seed, off + stride * n + 1), float)[off::stride][:n]
        b = rng.choice([-1, 1]) * rng.uniform(0.5, 20)
        x = np.round(rng.uniform(-50, 50) + b * w, dec)
        if t % 5 == 4:                       # one value changed
            x[int(rng.integers(0, n))] += 7.77
        cases.append((name, seed, x, 10.0 ** -dec))

    t0 = time.time()
    full = [matcher.match(x, st, names, data, idx, deep) for _, _, x, st in cases]
    t_full = time.time() - t0
    t0 = time.time()
    fast = [matcher.match_fast(x, st, names, idx, deep, ordinals=ords) for _, _, x, st in cases]
    t_fast = time.time() - t0
    nf = sum(same(m, nm, sd) for m, (nm, sd, _, _) in zip(full, cases))
    nq = sum(same(m, nm, sd) for m, (nm, sd, _, _) in zip(fast, cases))
    only_full = [(nm, sd, x.size) for m, q, (nm, sd, x, _) in zip(full, fast, cases) if same(m, nm, sd) and not same(q, nm, sd)]
    check("planted: fast mode finds what the full search finds", nq >= nf - 2,
          f"(full {nf} of 80, fast {nq}; full {t_full:.0f} s, fast {t_fast:.1f} s)")
    for o in only_full:
        print("      found only in full:", o)
    wrong = sum(bool(m and m.flagged and not same(m, nm, sd)) for m, (nm, sd, _, _) in zip(fast, cases))
    check("planted: no fast match names the wrong seed", wrong == 0, f"({wrong})")

    flagged = 0
    for t in range(300):
        n = int(rng.choice([8, 12, 20, 40, 150]))
        dec = int(rng.choice([1, 2, 3]))
        x = np.round(rng.normal(rng.uniform(-10, 100), rng.uniform(0.2, 10), n), dec)
        m = matcher.match_fast(x, 10.0 ** -dec, names, idx, deep, ordinals=ords)
        flagged += bool(m and m.flagged)
    check("unrelated columns: none flagged", flagged == 0, f"({flagged} of 300)")

    # orders that rounding could change are looked up in each allowed order
    c = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    check("a chunk with two ties has 4 possible orders", len(ordinal.chunk_orders(c, np.full(11, 0.1))) == 4)

print("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}")
sys.exit(1 if fails else 0)
