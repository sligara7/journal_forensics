import sys, csv
import numpy as np

rng = np.random.default_rng()
# injections: oligomycin after cycle 3, FCCP after 6, rotenone/antimycin A after 9
phase = [1, 1, 1, 0.65, 0.65, 0.65, 1.7, 1.7, 1.7, 0.25, 0.25, 0.25]
phase_ecar = [1, 1, 1, 1.35, 1.35, 1.35, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1]

with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["well", "cycle", "time_min", "OCR_pmol_per_min", "ECAR_mpH_per_min"])
    for wi in range(8):
        well = "ABCDEFGH"[wi] + "3"
        o0 = rng.normal(180, 25)
        e0 = rng.normal(45, 6)
        for c in range(12):
            t = 6.5 * (c + 1) + rng.normal(0, 0.1)
            ocr = max(o0 * phase[c] * rng.normal(1, 0.04), 8)
            ecar = max(e0 * phase_ecar[c] * rng.normal(1, 0.05), 3)
            w.writerow([well, c + 1, f"{t:.1f}", f"{ocr:.1f}", f"{ecar:.1f}"])
