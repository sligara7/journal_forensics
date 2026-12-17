import sys, csv
import numpy as np

rng = np.random.default_rng()
compounds = {"Compound A": 8.0, "Compound B": 40.0, "Compound C": 250.0}  # IC50 in uM
hill = {"Compound A": 1.2, "Compound B": 1.0, "Compound C": 1.6}
concs = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]  # uM
blank = 0.055  # media-only OD

with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["compound", "concentration_uM", "replicate", "absorbance_570nm_OD", "viability_percent"])
    for c, ic50 in compounds.items():
        plate_scale = rng.normal(1.0, 0.04)
        for conc in concs:
            frac = 1 / (1 + (conc / ic50) ** hill[c])
            for r in range(1, 5):
                od = blank + 1.05 * plate_scale * (0.03 + 0.97 * frac) * rng.normal(1, 0.06)
                od = max(od, 0.04)
                viab = (od - blank) / (1.05 * plate_scale - blank) * 100
                w.writerow([c, conc, r, f"{od:.3f}", f"{viab:.1f}"])
