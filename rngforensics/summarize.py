"""Summarize planted_results.csv: detection by column length and rounding, false matches."""
import csv
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "planted_results.csv")))

pos = [r for r in rows if r["kind"] == "planted"]
neg = [r for r in rows if r["kind"] != "planted"]
flag = lambda r: r.get("found_flagged") == "True"

print(f"planted: {sum(flag(r) for r in pos)}/{len(pos)} flagged, "
      f"{sum(r['correct_source']=='True' for r in pos)} with the exact source")
print(f"unrelated: {sum(flag(r) for r in neg)}/{len(neg)} flagged (false matches); "
      f"{sum(r.get('found_exact_fit')=='True' for r in neg)} passed exact fit at any strength")

print("\nby column length (planted: flagged/total | unrelated: flagged/total)")
for n in sorted({int(r["n"]) for r in rows}):
    p = [r for r in pos if int(r["n"]) == n]; q = [r for r in neg if int(r["n"]) == n]
    print(f"  n={n:>2}: {sum(map(flag,p))}/{len(p)} | {sum(map(flag,q))}/{len(q)}")

print("\nplanted, by rounding step / |b|")
bins = [(0, 1e-3), (1e-3, 1e-2), (1e-2, 0.05), (0.05, 1)]
for lo, hi in bins:
    p = [r for r in pos if lo <= float(r["step_over_b"]) < hi]
    print(f"  {lo:g}-{hi:g}: {sum(map(flag,p))}/{len(p)}")

missed = [r for r in pos if not flag(r)]
why = defaultdict(int)
for r in missed:
    if r.get("found_exact_fit") == "True":
        why["exact fit but strength below 6"] += 1
    elif r.get("found_seed", "") == "":
        why["not found by screen"] += 1
    else:
        why["screen found a candidate, exact fit failed"] += 1
print("\nwhy planted columns were missed:", dict(why))
