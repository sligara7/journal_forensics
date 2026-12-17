"""Experiment 2: mouse body weight, weekly for 8 weeks, 10 control and 10
treated mice (160 rows). Each mouse has its own baseline and growth trend;
treated mice gain slightly less. Weights read on a balance to 0.01 g."""
import csv
import sys

import numpy as np

out_path = sys.argv[1]
rng = np.random.default_rng(2202)

rows = []
for group, n_mice, slope_mean in (("control", 10, 0.22), ("treated", 10, 0.08)):
    for m in range(1, n_mice + 1):
        mouse_id = f"{group[:1].upper()}{m:02d}"
        baseline = rng.normal(24.5, 1.1)                 # g, week 0 weight
        slope = rng.normal(slope_mean, 0.05)             # g per week
        for week in range(1, 9):
            # growth slows a little over time, with week-to-week scale noise
            mean_w = baseline + slope * week - 0.004 * week**2
            weight = mean_w + rng.normal(0, 0.22)
            rows.append({
                "mouse_id": mouse_id,
                "group": group,
                "week": week,
                "body_weight_g": f"{weight:.2f}",
            })

with open(out_path, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
