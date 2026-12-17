#!/usr/bin/env python3
"""Pre/post questionnaire scores for 80 participants.

Anxiety: GAD-7 total (7 items scored 0-3, total 0-21).
Quality of life: EQ-VAS (0-100 points; respondents favour multiples of 5).
A few participants drop out before the post assessment (blank cells).
"""
import csv
import sys

import numpy as np

out = sys.argv[1]
rng = np.random.default_rng()

N = 80


def gad7_from_latent(theta):
    """Sum of 7 ordinal items (0-3) driven by a latent severity."""
    thresholds = np.array([-0.6, 0.6, 1.7])
    total = 0
    for _ in range(7):
        item_loc = rng.normal(0, 0.35)
        x = theta + item_loc + rng.logistic(0, 0.55)
        total += int(np.sum(x > thresholds))
    return total


def vas_round(v):
    v = float(np.clip(v, 0, 100))
    u = rng.random()
    if u < 0.55:
        return int(5 * round(v / 5))
    if u < 0.75:
        return int(10 * round(v / 10))
    return int(round(v))


rows = []
for i in range(N):
    pid = f"P{i + 1:03d}"
    age = int(np.clip(round(rng.normal(41, 13)), 18, 75))
    sex = rng.choice(["F", "M"], p=[0.62, 0.38])
    # baseline latent anxiety (clinical sample, moderate on average)
    theta_pre = rng.normal(0.9, 0.55)
    improvement = rng.normal(0.45, 0.4)
    theta_post = theta_pre - improvement + rng.normal(0, 0.2)

    gad_pre = gad7_from_latent(theta_pre)
    gad_post = gad7_from_latent(theta_post)

    qol_pre = 78 - 18 * theta_pre + rng.normal(0, 11)
    qol_post = 78 - 18 * theta_post + rng.normal(0, 11) + rng.normal(2, 4)

    dropped = rng.random() < 0.08
    rows.append([
        pid, age, sex, gad_pre,
        "" if dropped else gad_post,
        vas_round(qol_pre),
        "" if dropped else vas_round(qol_post),
    ])

with open(out, "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["participant_id", "age_years", "sex", "GAD7_pre_score_0-21",
                 "GAD7_post_score_0-21", "EQVAS_pre_score_0-100", "EQVAS_post_score_0-100"])
    wr.writerows(rows)
