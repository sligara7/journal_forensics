"""Experiment 5: clinical trial, 60 patients in 2 arms (30 placebo, 30 active),
systolic and diastolic blood pressure at baseline and at week 12. Clinic
readings are whole mmHg; the active arm lowers BP modestly."""
import csv
import sys

import numpy as np

out_path = sys.argv[1]
rng = np.random.default_rng(5505)

rows = []
arms = ["placebo"] * 30 + ["active"] * 30
rng.shuffle(arms)
for n, arm in enumerate(arms, start=1):
    age = int(np.clip(rng.normal(56, 9), 30, 80))
    sex = rng.choice(["F", "M"], p=[0.48, 0.52])
    sbp0 = np.clip(rng.normal(146, 9), 125, 185)
    dbp0 = np.clip(rng.normal(92, 6), 80, 110)
    # active arm: about 9 mmHg systolic and 5 mmHg diastolic average fall
    sbp_fall = rng.normal(9.0 if arm == "active" else 1.0, 6.0)
    dbp_fall = rng.normal(5.0 if arm == "active" else 0.5, 3.5)
    sbp12 = sbp0 - sbp_fall
    dbp12 = dbp0 - dbp_fall
    rows.append({
        "patient_id": f"P{n:03d}",
        "arm": arm,
        "age_years": age,
        "sex": sex,
        "sbp_baseline_mmHg": int(round(sbp0)),
        "dbp_baseline_mmHg": int(round(dbp0)),
        "sbp_week12_mmHg": int(round(sbp12)),
        "dbp_week12_mmHg": int(round(dbp12)),
    })

with open(out_path, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
