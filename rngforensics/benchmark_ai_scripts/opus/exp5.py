#!/usr/bin/env python3
"""UV-Vis absorbance spectra, 200-800 nm in 2 nm steps, 4 samples.

Double-beam spectrophotometer, 1 cm quartz cuvette, solvent-blanked.
Samples are a dilution series of one dye (bands near 265, 340 and 520 nm).
Readings get noisy and flatten near the photometric limit below ~230 nm.
Small step at the 350 nm lamp change-over. Absorbance in AU, 4 decimals.
"""
import csv
import sys

import numpy as np

out = sys.argv[1]
rng = np.random.default_rng()

wl = np.arange(200, 801, 2).astype(float)

bands = [  # center nm, width (sigma) nm, molar abs. at center (L/mol/cm)
    (212.0, 14.0, 52000.0),
    (265.0, 16.0, 21000.0),
    (340.0, 22.0, 6500.0),
    (520.0, 38.0, 14500.0),
]


def eps(w):
    e = np.zeros_like(w)
    for c, s, a in bands:
        e += a * np.exp(-0.5 * ((w - c) / s) ** 2)
    return e


concs_uM = [10.0, 25.0, 50.0, 75.0]
names = [f"S{i + 1}_{c:g}uM_abs_AU" for i, c in enumerate(concs_uM)]
LIMIT = 3.6

spectra = []
for c in concs_uM:
    a = eps(wl) * c * 1e-6
    # weak scattering tail and a tiny baseline offset
    a += rng.uniform(0.002, 0.008) * (400.0 / wl) ** 4
    a += rng.normal(0, 0.0015)
    a[wl < 350] += rng.normal(0, 0.0008)  # lamp change-over step
    # stray light: measured A saturates toward the photometric limit
    stray = 10 ** (-LIMIT)
    t = 10 ** (-a)
    a_meas = -np.log10((t + stray) / (1 + stray))
    # noise grows with absorbance and at short wavelength (less light)
    sd = 0.0004 + 0.0004 * 10 ** (a_meas / 1.6) / 10 + np.where(wl < 230, 0.004, 0.0)
    a_meas = a_meas + rng.normal(0, 1, wl.size) * sd
    spectra.append(np.round(a_meas, 4))

with open(out, "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["wavelength_nm"] + names)
    for i, w in enumerate(wl):
        wr.writerow([int(w)] + [f"{s[i]:.4f}" for s in spectra])
