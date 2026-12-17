#!/usr/bin/env python3
"""Isolated reaction yield vs temperature and catalyst loading, in duplicate.

7 temperatures x 3 loadings x 2 replicates = 42 runs, listed in the
randomized order they were run. Yield rises with conversion (Arrhenius,
fixed reaction time) and falls at high temperature from decomposition.
"""
import csv
import math
import sys

import numpy as np

out = sys.argv[1]
rng = np.random.default_rng()

temps_C = [40, 50, 60, 70, 80, 90, 100]
loadings = [0.5, 1.0, 2.0]  # mol%
t_h = 4.0

Ea = 62000.0      # J/mol
R = 8.314
k_ref = 0.10      # 1/h per mol% at 60 C
Ed = 110000.0     # decomposition activation energy
kd_ref = 0.004    # 1/h at 60 C

runs = []
for T in temps_C:
    for cat in loadings:
        for rep in (1, 2):
            runs.append((T, cat, rep))
order = rng.permutation(len(runs))

rows = []
for run_no, idx in enumerate(order, start=1):
    T, cat, rep = runs[idx]
    TK = T + 273.15
    arr = math.exp(-Ea / R * (1 / TK - 1 / 333.15))
    k = k_ref * arr * cat ** 0.85
    kd = kd_ref * math.exp(-Ed / R * (1 / TK - 1 / 333.15))
    # A -> B (k), B -> decomposition (kd)
    if abs(k - kd) > 1e-9:
        b = k / (kd - k) * (math.exp(-k * t_h) - math.exp(-kd * t_h))
    else:
        b = k * t_h * math.exp(-k * t_h)
    iso_loss = rng.normal(0.93, 0.02)          # workup/isolation losses
    y = 100 * b * iso_loss + rng.normal(0, 1.6)
    y = min(max(y, 0.0), 99.0)
    rows.append([run_no, T, cat, rep, round(y, 1)])

with open(out, "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["run", "temperature_C", "catalyst_loading_mol%", "replicate", "isolated_yield_%"])
    for r in rows:
        wr.writerow([r[0], r[1], f"{r[2]:.1f}", r[3], f"{r[4]:.1f}"])
