import sys, csv
import numpy as np

rng = np.random.default_rng()
hours = range(1, 9)
# relative profile over the night (delta falls, alpha/beta rise toward morning)
base = {"delta": (60, [1.6, 1.5, 1.2, 1.0, 0.8, 0.7, 0.6, 0.5]),
        "theta": (14, [0.9, 1.0, 1.1, 1.1, 1.2, 1.2, 1.1, 1.1]),
        "alpha": (8, [1.0, 0.9, 0.9, 0.9, 1.0, 1.1, 1.3, 1.5]),
        "beta": (4, [0.8, 0.8, 0.8, 0.9, 1.0, 1.1, 1.3, 1.4])}

with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["subject_id", "hour_of_night", "delta_power_uV2", "theta_power_uV2", "alpha_power_uV2", "beta_power_uV2"])
    for s in range(1, 13):
        subj = {b: rng.lognormal(0, 0.25) for b in base}
        for h in hours:
            row = [f"S{s:02d}", h]
            for b, (m, prof) in base.items():
                v = m * prof[h - 1] * subj[b] * rng.lognormal(0, 0.15)
                row.append(f"{v:.2f}")
            w.writerow(row)
