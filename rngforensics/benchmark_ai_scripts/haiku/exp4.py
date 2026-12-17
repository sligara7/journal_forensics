"""Experiment 4: tensile tests on 3 alloys, 15 specimens each (45 rows).
Typical handbook-scale strengths for each temper, with specimen-to-specimen
scatter. Stresses in MPa to 1 decimal, elongation in % to 1 decimal."""
import csv
import sys

import numpy as np

out_path = sys.argv[1]
rng = np.random.default_rng(4404)

alloys = {
    # alloy: (UTS mean, UTS sd, yield/UTS ratio, elongation mean, elongation sd)
    "AL-6061-T6": (312.0, 5.0, 0.88, 12.5, 0.9),
    "AL-7075-T6": (571.0, 8.0, 0.88, 11.0, 1.1),
    "AL-2024-T3": (485.0, 7.0, 0.71, 18.0, 1.6),
}

rows = []
for alloy, (uts_mu, uts_sd, ratio, el_mu, el_sd) in alloys.items():
    for i in range(1, 16):
        uts = rng.normal(uts_mu, uts_sd)
        ys = uts * ratio * rng.normal(1.0, 0.012)
        elong = max(0.5, rng.normal(el_mu, el_sd))
        rows.append({
            "specimen_id": f"{alloy[3:7].replace('-', '')}-{i:02d}",
            "alloy": alloy,
            "gauge_diameter_mm": f"{rng.normal(6.35, 0.01):.3f}",
            "ultimate_tensile_strength_MPa": f"{uts:.1f}",
            "yield_strength_0p2pct_MPa": f"{ys:.1f}",
            "elongation_at_break_pct": f"{elong:.1f}",
        })

with open(out_path, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
