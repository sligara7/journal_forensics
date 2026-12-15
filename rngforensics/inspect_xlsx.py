import sys, openpyxl
wb = openpyxl.load_workbook(sys.argv[1], data_only=True)
for ws in wb.worksheets:
    print("SHEET", ws.title, ws.max_row, "x", ws.max_column)
    for r in ws.iter_rows(min_row=1, max_row=min(ws.max_row, 30), values_only=True):
        print([("" if v is None else (round(v,6) if isinstance(v,float) else v)) for v in r][:20])
