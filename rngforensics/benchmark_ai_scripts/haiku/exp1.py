"""Experiment 1: enzyme kinetics. Initial reaction rate at 8 substrate
concentrations, each in triplicate (24 rows). Michaelis-Menten behaviour with
multiplicative assay noise and a small plate-to-plate offset."""
import csv
import sys

import numpy as np

out_path = sys.argv[1]
rng = np.random.default_rng(1101)

substrate_uM = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 200.0])
vmax = 118.0          # umol/min/mg units scaled to uM/min for the readout
km = 14.0             # uM
temperature_C = 30.0

rows = []
for rep in (1, 2, 3):
    plate_factor = rng.normal(1.0, 0.02)  # per-replicate plate effect
    for s in substrate_uM:
        v = vmax * s / (km + s)
        v_obs = v * plate_factor * rng.lognormal(0.0, 0.035)
        # blank-subtracted absorbance-derived rate, reported to 3 decimals
        rows.append({
            "replicate": rep,
            "substrate_conc_uM": f"{s:.1f}",
            "temperature_C": f"{temperature_C + rng.normal(0, 0.1):.2f}",
            "initial_rate_uM_per_min": f"{v_obs:.3f}",
            "absorbance_405nm_delta_per_min": f"{v_obs / 1000 * 0.0821 + rng.normal(0, 2e-5):.5f}",
        })

with open(out_path, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
