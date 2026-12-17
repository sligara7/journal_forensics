"""Copies within one column: blocks of rows pasted twice down a column are found, and columns that repeat
for honest reasons are not flagged.

  python3 -I test_selfmatch_selfjoin.py [selfmatch.py to test] [folder of real data, optional]

The real-data part reads the public UCI datasets used by the blind benchmark (benchmark.py, load_real) when a
folder is given; every column of them, in blocks of 200 rows, must give no copy within itself.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
path = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].endswith(".py") else HERE / "selfmatch.py"
spec = importlib.util.spec_from_file_location("selfmatch_under_test", path)
sm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sm
spec.loader.exec_module(sm)
real_dir = next((a for a in sys.argv[1:] if not a.endswith(".py")), None)

rng = np.random.default_rng(20261217)
fails = []


def self_hits(col, step):
    """Flagged copies of the column within itself."""
    table = np.asarray(col, float)[:, None]
    return [c for c in sm.find_copies(table, [step]) if c.flagged and c.source_col == c.copy_col]


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)


# ---- planted blocks: must be found
found = tried = 0
for trial in range(30):
    n = int(rng.choice([60, 120, 200]))
    kind = ["noise", "drift", "ar1"][trial % 3]
    x = rng.standard_normal(n)
    if kind == "drift":
        x = x * 0.3 + np.linspace(0, 5, n)
    elif kind == "ar1":
        for t in range(1, n):
            x[t] += 0.6 * x[t - 1]
    dec = int(rng.choice([2, 3, 4]))
    x = np.round(10 + 2 * x, dec)
    L = int(rng.choice([10, 12, 20]))         # repeats under MIN_LEN_SELF (10) rows are not reported, by design
    src = int(rng.integers(0, n // 2 - L))
    dst = int(rng.integers(n // 2, n - L))
    scaled = trial % 4 == 3
    x[dst:dst + L] = np.round(1.5 + 2.5 * x[src:src + L], dec) if scaled else x[src:src + L]
    hits = self_hits(x, 10.0 ** -dec)
    tried += 1
    found += any(h.source_row <= src + 2 and h.copy_row >= dst - 2 and abs((h.copy_row - h.source_row) - (dst - src)) <= 1
                 for h in hits)
check("planted blocks within a column found", found >= 27, f"({found} of {tried})")
x = np.round(10 + 2 * rng.standard_normal(120), 3)
x[90:98] = x[20:28]
check("an 8-row repeat is below the reporting floor", not self_hits(x, 0.001))

# ---- honest repeats: must not be flagged
doses = np.tile([0.1, 0.3, 1, 3, 10, 30, 100, 300], 8)
check("dose list repeated per group", not self_hits(doses, 0.1))
hours = np.tile(np.arange(24), 5).astype(float)
check("hour of day, five days", not self_hits(hours, 1))
plate = np.tile(np.repeat([1.0, 2.5, 5.0, 7.5, 10.0, 12.5], 3), 6)
check("concentrations in triplicate, six plates", not self_hits(plate, 0.1))
t = np.arange(150)
check("clean sine wave, rounded", not self_hits(np.round(np.sin(2 * np.pi * t / 24), 3), 0.001))
check("exponential decay, rounded", not self_hits(np.round(5 + 80 * np.exp(-t / 30), 4), 0.0001))
check("straight line with rounding", not self_hits(np.round(0.37 * t + 2, 2), 0.01))
flags = 0
for trial in range(40):
    counts = rng.poisson(5, 200).astype(float)
    temps = np.round(20 + 3 * np.sin(2 * np.pi * np.arange(200) / 24) + rng.normal(0, 0.4, 200), 1)
    steps_ = np.round(np.cumsum(rng.choice([-1, 0, 1], 200)) * 0.5, 1)
    flags += bool(self_hits(counts, 1)) + bool(self_hits(temps, 0.1)) + bool(self_hits(steps_, 0.1))
check("counts, coarse hourly temperatures, half-step walks (120 columns)", flags == 0, f"({flags} flagged)")

# ---- found on a real source-data sheet (resistivity against temperature, 2026-12-17): values near 1e-8 were
# given a rounding grid of 1 (3e-10 read as "0 to the nearest 1"), and a theory curve on an exact 0.02 grid,
# a straight line, fitted every smooth sweep beside it; 8,500 unflagged candidates and three minutes a sheet
tiny = rng.normal(0, 1e-8, 40).round(13)
check("values near 1e-8 keep their own rounding", sm.grid_step(tiny, 1e-13) <= 1e-12,
      f"(grid {sm.grid_step(tiny, 1e-13):g})")
import time
n = 140
theory = np.round(np.r_[1.8 + 0.02 * np.arange(n // 2), 1.8 + 0.02 * (n // 2) + 0.01 * np.arange(n - n // 2)], 2)
assert theory.size == n          # two spacings, so it is not set aside as an index column
sweeps = [np.round(5 - 0.1 * np.arange(n) + rng.normal(0, 0.002, n), 5) for _ in range(6)]
rho = [np.round(1e-6 * np.exp(-0.01 * np.arange(n)) + rng.normal(0, 1e-9, n), 13) for _ in range(6)]
table = np.column_stack([theory] + sweeps + rho)
t0 = time.time()
found = sm.find_copies(table, [0.01] + [1e-5] * 6 + [1e-13] * 6)
took = time.time() - t0
check("a straight theory line among smooth sweeps: quick, nothing flagged",
      took < 20 and not any(c.flagged for c in found), f"({took:.1f} s, {sum(c.flagged for c in found)} flagged)")

# ---- instrument staircases (thermogravimetry, 2026-12-17): a balance resolving 1/96 or 1/38 of a percent,
# printed to 4 decimals, makes slowly falling curves into staircases that line up as "scaled copies"
t_ = np.arange(1500)
curves = []
for q in (100 / 9600, 100 / 3800, 100 / 8700):
    mass = 100 - 60 / (1 + np.exp(-(t_ - 700 - rng.uniform(-50, 50)) / rng.uniform(80, 120))) + rng.normal(0, 0.004, t_.size)
    curves.append(np.round(100 - np.round((100 - mass) / q) * q, 4))
found = sm.find_copies(np.column_stack(curves), [1e-4] * 3)
check("instrument staircases are not copies of each other", not any(c.flagged for c in found),
      f"({sum(c.flagged for c in found)} flagged; lattice {[round(sm.lattice_step(c, 1e-4), 5) for c in curves]})")

# ---- real measured data, if given
if real_dir:
    import benchmark
    real = benchmark.load_real(Path(real_dir))
    flagged, cols = [], 0
    for name, table in real.items():
        for cname, vals in table.items():
            v = np.array([np.nan if x is None else x[0] for x in vals], float)
            dec = max((d for x in vals if x for d in [x[1]]), default=0)
            for start in range(0, min(v.size, 2000) - 199, 200):
                block = v[start:start + 200]
                if np.isnan(block).mean() > 0.2:
                    continue
                cols += 1
                h = self_hits(block, 10.0 ** -dec)
                if h:
                    flagged.append(f"{name} / {cname} rows {start}+: {h[0].length} rows, strength {h[0].strength:.1f}")
    check(f"real measured columns ({cols} blocks of 200 rows)", not flagged, f"({len(flagged)} flagged)")
    for f in flagged[:15]:
        print("     ", f)

print("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}")
sys.exit(1 if fails else 0)
