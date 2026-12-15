"""Blind run of the RNG matcher on Hoijman et al., Nature 590, 618-623 (2021), Fig. 2h
"direction angles" (Source Data MOESM19, sheet Fig2h, F3:F80). The matcher is told
nothing about the generator, seed or position.

usage: python3 -I run_hoijman.py <41586_2021_3200_MOESM19_ESM.xlsx> <seedlib.npz>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this code folder only

import numpy as np
import openpyxl

import matcher
import seedlib

ws = openpyxl.load_workbook(sys.argv[1], read_only=True, data_only=True)["Fig2h"]
cells = [ws[f"F{r}"].value for r in range(3, 81)]
x = np.array(cells, float)
step = matcher.infer_step(repr(v) for v in cells)
names, data = seedlib.load(sys.argv[2])
idx = matcher.Index(data)
m = matcher.match(x, step, names, data, idx)
print(f"{len(x)} values, rounding step {step:g}")
print(m)
