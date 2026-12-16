"""Run the RNG matcher over every numeric column of a workbook.

For each sheet and each column, take the runs of consecutive numeric cells
(at least MIN_N), and test each run, in blocks of at most BLOCK values, in
three forms:
  raw   the values as published
  log   natural log, for all-positive runs (log-normal data: exp(mu + sigma*z))
  frac  the fractional part, for runs whose integer parts vary (integer + rand)
The rounding step comes from the decimals the cells carry. Only flagged
matches (strength >= 6) are printed and written.

usage: python3 -I run_workbook.py <workbook.xlsx> <seedlib.npz> <out.json> [label] [sheets] [max_blocks]
  sheets      comma-separated sheet names to test (default: all)
  max_blocks  test at most this many blocks per run of cells (default: all)

Memory: Index + DeepIndex take ~3 GB; run one scan at a time on a 7 GB machine
(two concurrent scans were OOM-killed on 2026-12-15).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this code folder only

import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter

import matcher
import seedlib

MIN_N = 8
BLOCK = 150


def runs(values):
    """(start_row_index, [cells]) for each run of consecutive numeric cells."""
    out, cur, start = [], [], None
    for i, v in enumerate(values):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if not cur:
                start = i
            cur.append(v)
        else:
            if len(cur) >= MIN_N:
                out.append((start, cur))
            cur = []
    if len(cur) >= MIN_N:
        out.append((start, cur))
    return out


def forms(cells):
    """(form, values, per-value rounding steps, values as published)."""
    x = np.array(cells, float)
    steps = matcher.infer_steps([repr(v) for v in cells])
    yield "raw", x, steps, x
    if np.all(x > 0):
        # rounding of x maps to step/x in log space, value by value
        yield "log", np.log(x), steps / x, x
    ip = np.floor(x)
    if np.unique(ip).size > 1 and steps.max() < 0.5:
        yield "frac", x - ip, steps, x


def main(path, lib, out_path, label="", sheets="", max_blocks=""):
    names, data = seedlib.load(lib)
    idx = matcher.Index(data)
    deep = matcher.DeepIndex(names)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    want = [s.strip() for s in sheets.split(",") if s.strip()]
    max_b = int(max_blocks) if max_blocks else None
    found, tested, t0 = [], 0, time.time()
    for ws in wb.worksheets:
        if want and ws.title not in want:
            continue
        cols = {}
        for r, row in enumerate(ws.iter_rows(values_only=True), 1):
            for c, v in enumerate(row, 1):
                cols.setdefault(c, {})[r] = v
        for c, cells in cols.items():
            maxr = max(cells)
            seq = [cells.get(r) for r in range(1, maxr + 1)]
            for start, run in runs(seq):
                for b0 in list(range(0, len(run), BLOCK))[:max_b]:
                    block = run[b0:b0 + BLOCK]
                    if len(block) < MIN_N:
                        continue
                    for form, x, steps, orig in forms(block):
                        if np.unique(x).size < 5 or not np.isfinite(x).all():
                            continue
                        tested += 1
                        m = matcher.match(x, steps, names, data, idx, deep=deep, orig=orig)
                        if m and m.flagged:
                            row0 = start + 1 + b0
                            rec = {"sheet": ws.title, "column": get_column_letter(c),
                                   "rows": f"{row0}-{row0 + len(block) - 1}", "n": len(block),
                                   "form": form, **matcher.as_row(m)}
                            rec["stream"] = str(rec["stream"])
                            rec["same_output"] = seedlib.same_output(rec["stream"], m.seed)
                            found.append(rec)
                            print(f"  {ws.title}!{rec['column']}{rec['rows']} n={len(block)} {form}: "
                                  f"{rec['stream']} seed {m.seed} offset {m.offset} stride {m.stride} "
                                  f"b={m.b:.6g} a={m.a:.6g} fit {m.k}/{m.n} strength {m.strength:.1f}"
                                  + "".join(f" (same numbers: {s})" for s in rec["same_output"]), flush=True)
    json.dump({"file": os.path.basename(path), "label": label, "blocks_tested": tested,
               "flagged": found}, open(out_path, "w"), indent=1)
    print(f"{label}: {tested} blocks tested, {len(found)} flagged, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(*sys.argv[1:7])
