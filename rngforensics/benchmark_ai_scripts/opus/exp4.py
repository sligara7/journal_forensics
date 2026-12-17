#!/usr/bin/env python3
"""Plate-reader growth curves: OD600 every 30 min for 12 h.

3 strains x 3 biological replicates, 200 uL in a 96-well plate, 37 C.
Raw readings include the medium/plate blank (~0.09). Wide format: one row
per read (25 rows), one column per well.
"""
import csv
import sys

import numpy as np

out = sys.argv[1]
rng = np.random.default_rng()

times_min = np.arange(0, 12 * 60 + 1, 30)
t_h = times_min / 60.0

# Zwietering-modified Gompertz: A (max OD rise), mu (1/h), lag (h)
strains = {
    "WT":      dict(A=1.05, mu=0.42, lag=1.6),
    "deltaX":   dict(A=0.78, mu=0.30, lag=2.4),
    "compX":   dict(A=0.99, mu=0.39, lag=1.8),
}


def gompertz(t, A, mu, lag):
    return A * np.exp(-np.exp(mu * np.e / A * (lag - t) + 1))


cols = {}
for s, p in strains.items():
    for rep in (1, 2, 3):
        A = p["A"] * rng.normal(1, 0.04)
        mu = p["mu"] * rng.normal(1, 0.06)
        lag = p["lag"] + rng.normal(0, 0.2)
        blank = rng.normal(0.088, 0.003)
        inoc = rng.normal(0.006, 0.0012)
        od = blank + inoc + gompertz(t_h, A, mu, lag)
        # reader noise: small absolute plus proportional part
        od = od + rng.normal(0, 0.0025, t_h.size) + od * rng.normal(0, 0.008, t_h.size)
        cols[f"{s}_rep{rep}_OD600"] = np.round(od, 3)

with open(out, "w", newline="") as f:
    wr = csv.writer(f)
    names = list(cols)
    wr.writerow(["time_min"] + names)
    for i, tm in enumerate(times_min):
        wr.writerow([int(tm)] + [f"{cols[n][i]:.3f}" for n in names])
