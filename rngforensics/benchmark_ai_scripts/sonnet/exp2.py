import sys, csv
import numpy as np

rng = np.random.default_rng()
treat = {"Control": (28.0, 4.5, 9.0), "Fertilizer A": (35.0, 5.0, 11.0), "Fertilizer B": (41.0, 6.0, 12.5)}

with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["plant_id", "treatment", "height_cm", "leaf_count"])
    n = 1
    for t, (mh, sh, ml) in treat.items():
        for _ in range(25):
            h = rng.normal(mh, sh)
            leaves = rng.poisson(max(ml + 0.08 * (h - mh) * 3, 3))
            w.writerow([f"P{n:03d}", t, f"{max(h, 8):.1f}", int(leaves)])
            n += 1
