"""Repeated values inside the delta-ECAR and Max-ECAR summary block of MOESM6 (rows below 'delta ECAR')."""
import sys, collections, openpyxl
ws = openpyxl.load_workbook(sys.argv[1], data_only=True)["Sheet1"]
top = next(r for r in range(1, ws.max_row + 1) if ws.cell(r, 1).value == "delta ECAR")
hdr_row = top + 1
for c in [1, 2, 3, 4, 6, 7, 8, 9]:
    vals, r = [], hdr_row + 1
    while r <= ws.max_row and isinstance(ws.cell(r, c).value, (int, float)):
        vals.append(ws.cell(r, c).value); r += 1
    rep = {v: n for v, n in collections.Counter(vals).items() if n > 1}
    kind = "delta ECAR" if c < 5 else "Max ECAR"
    print(f"{kind:10} {ws.cell(hdr_row, c).value:9}: rows {hdr_row+1}-{r-1}, {len(vals)} values, "
          f"{len(set(vals))} distinct; repeated: {rep}")
