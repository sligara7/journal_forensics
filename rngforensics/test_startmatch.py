"""Starting-window search: columns drawn right after seeding are found, unrelated columns are not.

  python3 -I test_startmatch.py

Builds a small starting-window library (seeds 0-1999 and the common larger seeds) in a temporary folder.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seedlib  # noqa: E402
import startmatch  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)


with tempfile.TemporaryDirectory() as tmp:
    startmatch.build(tmp, n_seeds=2000, workers=2, extra=[8675309, 20240101])
    idx = startmatch.StartIndex(tmp)
    rng = np.random.default_rng()
    names = [n for n in seedlib.STREAMS]

    # planted: every generator, strides 1-3, a range of lengths and decimals, seeds outside 0-999
    found = tried = 0
    missed = []
    for t in range(60):
        name = names[t % len(names)]
        seed = int(rng.choice([1101, 1515, 1999, 1010, 8675309, 20240101, 1234]))
        stride = 1 + t % 3
        n = int(rng.choice([8, 12, 20, 60, 150]))
        dec = int(rng.choice([2, 3, 4]))
        w = np.asarray(seedlib.stream(name, seed, stride * n), float)[::stride][:n]
        x = np.round(rng.uniform(-50, 50) + rng.uniform(0.5, 20) * w, dec)
        m = startmatch.match(x, 10.0 ** -dec, idx)
        tried += 1
        ok = bool(m and m.flagged and m.seed == seed and m.stride == stride and m.offset == 0)
        same = bool(m and m.flagged and f"{m.stream} seed {m.seed}" in seedlib.same_output(name, seed))
        found += ok or same
        if not (ok or same):
            missed.append((name, seed, stride, n, dec, m and (str(m.stream), m.seed, m.stride, round(m.strength, 1))))
    check("planted columns found", found >= 54, f"({found} of {tried})")
    for mm in missed:
        print("     missed", mm)

    # unrelated columns: none flagged
    flagged = 0
    for t in range(200):
        n = int(rng.choice([8, 10, 16, 30, 100]))
        x = np.round(rng.normal(rng.uniform(0, 100), rng.uniform(0.1, 10), n), int(rng.choice([1, 2, 3, 4])))
        m = startmatch.match(x, 10.0 ** -3, idx)
        flagged += bool(m and m.flagged)
    check("unrelated columns not flagged", flagged == 0, f"({flagged} of 200)")

    # a later column (not at the start) is not this search's job and must not be mistaken for one
    w = np.asarray(seedlib.stream("numpy.RandomState.randn", 1500, 400), float)[200:240]
    m = startmatch.match(np.round(10 + 2 * w, 3), 1e-3, idx)
    check("column from later in a stream: no false start match", not (m and m.flagged))

    # end to end through the screen: four columns drawn one after another from one seed, two unrelated
    import csv
    import matcher
    import screen
    g = np.random.default_rng(1515)
    cols = [np.round(g.normal(mu, sd, 40), 3) for mu, sd in ((12, 2), (30, 5), (0.8, 0.1), (150, 20))]
    other = [np.round(rng.normal(50, 4, 40), 3), np.round(rng.normal(5, 1, 40), 3)]
    book = Path(tmp) / "sheet.csv"
    with open(book, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["unrelated 1", "A", "B", "C", "D", "unrelated 2"])
        for i in range(40):
            w.writerow([other[0][i]] + [c[i] for c in cols] + [other[1][i]])
    lib = Path(tmp) / "lib.npz"
    seedlib.build(lib, n_seeds=20)
    lnames, ldata = seedlib.load(lib)
    eng = screen.Engine(lnames, ldata, matcher.DeepIndex(lnames), idx)
    info, records, asked = screen.run(book, eng)
    got = {r.column: [(m["stream"], m["seed"], m.get("found_by")) for m in r.matches if m["check"] == "seed"] for r in records}
    print("     ", got)
    want = all(any(s == "numpy.default_rng.standard_normal" and sd == 1515 for s, sd, _ in got[c]) for c in "BCDE")
    check("sheet: all four columns from one seed found", want)
    check("sheet: unrelated columns have no match", not got["A"] and not got["F"])
    check("sheet: one question for the four columns", len(asked) == 1 and sorted(asked[0]["columns"]) == list("BCDE"))
    check("report says what the starting-window search covers", any("Starting windows" in t for t in info["checked"]))

print("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}")
sys.exit(1 if fails else 0)
