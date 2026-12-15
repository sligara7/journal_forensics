"""Run self-match on Watson et al. 2021 Extended Data Fig. 1c Source Data (MOESM6).

Reads the 20-timepoint ECAR block (rows 3-22), names each well column by its
spreadsheet letter, records which group header it sits under, runs
selfmatch.find_copies, and independently lists exact column equalities so the
detector can be checked against a plain comparison.

usage: python3 -I run_watson.py <path to MOESM6.xlsx>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this code folder only

import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter

import selfmatch

wb = openpyxl.load_workbook(sys.argv[1], data_only=True)
ws = wb["Sheet1"]

# group headers in row 2; a group runs until the next header
groups, current = {}, None
for c in range(2, ws.max_column + 1):
    h = ws.cell(2, c).value
    if h:
        current = str(h).replace("Glycolysis Stress Test-", "")
    groups[c] = current

cols, names, values_text = [], [], []
for c in range(2, ws.max_column + 1):
    vals = [ws.cell(r, c).value for r in range(3, 23)]
    if all(isinstance(v, (int, float)) for v in vals):
        cols.append(np.array(vals, float)); names.append(c)
time = np.array([ws.cell(r, 1).value for r in range(3, 23)], float)

print("group spans:")
for g in dict.fromkeys(groups[c] for c in names):
    members = [get_column_letter(c) for c in names if groups[c] == g]
    print(f"  {g}: {len(members)} wells ({members[0]}-{members[-1]})")

table = np.column_stack([time] + cols)
steps = [1e-6] * table.shape[1]          # values carry 6 decimals
copies = selfmatch.find_copies(table, steps)

label = lambda k: get_column_letter(names[k - 1])
print(f"\nself-match: {sum(c.flagged for c in copies)} flagged of {len(copies)} fits found")
for c in copies:
    if c.flagged:
        a, b = names[c.source_col - 1], names[c.copy_col - 1]
        print(f"  {label(c.source_col)} -> {label(c.copy_col)} ({groups[a]} / {groups[b]}): "
              f"{c.length} rows from row {c.source_row}/{c.copy_row}, {c.kind}, "
              f"a={c.a:.4g} b={c.b:.6g}, max diff {c.max_resid:.2g}, strength {c.strength:.1f}")

print("\nplain check, identical columns:")
n_ident = 0
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        if np.array_equal(cols[i], cols[j]):
            n_ident += 1
            print(f"  {get_column_letter(names[i])} = {get_column_letter(names[j])} ({groups[names[i]]})")
print(f"  {n_ident} identical pairs; {20 * n_ident} identical readings")
