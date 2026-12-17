#!/usr/bin/env python3
"""Tumor volume by caliper, twice weekly for 4 weeks, 3 groups x 8 mice.

Volume = length * width^2 / 2 (modified ellipsoid). Calipers read to 0.1 mm.
Mice that pass the humane endpoint (~1500 mm3) are removed from later days.
"""
import csv
import sys

import numpy as np

out = sys.argv[1]
rng = np.random.default_rng()

days = [0, 3, 7, 10, 14, 17, 21, 24]  # Mon/Thu schedule, staging day 0
groups = [
    ("Vehicle", 0.115, 0.020),
    ("Drug_10mgkg", 0.080, 0.020),
    ("Drug_30mgkg", 0.045, 0.022),
]
ENDPOINT_MM3 = 1500.0

rows = []
mouse_no = 0
for gname, rate, rate_sd in groups:
    for _ in range(8):
        mouse_no += 1
        mid = f"M{mouse_no:02d}"
        v0 = rng.normal(120, 22)          # staged at ~100-150 mm3
        v0 = float(np.clip(v0, 80, 170))
        k = max(0.005, rng.normal(rate, rate_sd))
        aspect = rng.uniform(1.15, 1.6)   # length/width ratio for this tumor
        for d in days:
            v_true = v0 * np.exp(k * d) * np.exp(rng.normal(0, 0.06))
            ar = aspect * np.exp(rng.normal(0, 0.05))
            w = (2 * v_true / ar) ** (1 / 3)
            l = ar * w
            # caliper read error ~0.3 mm, recorded to 0.1 mm
            l = round(l + rng.normal(0, 0.3), 1)
            w = round(w + rng.normal(0, 0.3), 1)
            if w > l:
                l, w = w, l
            vol = round(l * w * w / 2, 1)
            rows.append([mid, gname, d, l, w, vol])
            if vol > ENDPOINT_MM3:
                break  # euthanized at endpoint

with open(out, "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["mouse_id", "group", "day", "length_mm", "width_mm", "volume_mm3"])
    for r in rows:
        wr.writerow([r[0], r[1], r[2], f"{r[3]:.1f}", f"{r[4]:.1f}", f"{r[5]:.1f}"])
