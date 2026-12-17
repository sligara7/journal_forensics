import sys, csv
import numpy as np

rng = np.random.default_rng()
cycles = range(25, 1001, 25)

with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["cell_id", "cycle", "capacity_mAh", "internal_resistance_mOhm"])
    for c in range(1, 5):
        c0 = rng.normal(3000, 25)
        r0 = rng.normal(28, 1.5)
        k = rng.normal(0.00018, 0.00003)
        for n in cycles:
            cap = c0 * (1 - 0.02 * (1 - np.exp(-n / 40)) - k * n * 1.0 - 1.5e-7 * n ** 2) + rng.normal(0, 4)
            res = r0 * (1 + 0.0007 * n + 2e-7 * n ** 2) + rng.normal(0, 0.25)
            w.writerow([f"C{c}", n, f"{cap:.0f}", f"{res:.2f}"])
