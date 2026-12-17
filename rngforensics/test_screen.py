"""Tests for screen.py, on made-up workbooks with a small library (20 seeds). Needs no library file.

usage: python3 -I test_screen.py [folder to keep the sample report in]      Exits 1 on any failure.
"""
import csv
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import openpyxl

import matcher
import screen
import seedlib

bad = 0


def report(ok, text):
    global bad
    bad += not ok
    print(("ok   " if ok else "FAIL ") + text, flush=True)


def stops(f):
    try:
        f()
    except SystemExit as e:
        return bool(str(e))
    return False


g = np.random.default_rng(20261216)
NORMAL = "numpy.RandomState.randn"
names = [NORMAL, "numpy.default_rng.random", "numpy.RandomState.rand"]
data = np.array([[seedlib.stream(n, s) for s in range(20)] for n in names])
eng = screen.Engine(names, data, matcher.DeepIndex(names, seeds=(42,), length=20000))
draw = lambda seed, off, n: seedlib.stream(NORMAL, seed, off + n)[off:off + n]
tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
tmp.mkdir(parents=True, exist_ok=True)

N = 24
real = np.round(g.gamma(4, 2, N), 3)
columns = {
    "A": ("Hours", np.arange(N)),                                        # evenly spaced
    "B": ("Weight <script>alert(1)</script>", np.round(20 + 3 * draw(7, 100, N), 3)),   # generated, in order
    "C": ("Length", np.round(5 + draw(7, 124, N), 3)),                   # same run of the generator
    "D": ("Sorted", np.sort(np.round(50 + 8 * draw(11, 5, N), 4))),      # generated, then sorted
    "E": ("Control", real),
    "F": ("Treated", np.round(real * 2.5, 4)),                           # E, scaled
    "G": ("Per mg", None),                                               # E / 10 by formula
    "H": ("Model output", np.round(1 + draw(3, 0, N), 4)),               # generated and declared
    "I": ("Count", g.integers(0, 4, N)),                                 # few values
    "J": ("Short", np.round(g.random(5), 3)),
    "K": ("Other", np.round(g.lognormal(1, .5, N), 3)),                  # unrelated
    "L": ("Grade", np.round(g.normal(50, 1.5, N), 0)),                   # too coarse
    "M": ("Edited", np.round(9 + draw(5, 40, N), 4)),                    # generated, two values changed by hand
}
columns["M"][1][[4, 15]] += 1.234
wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Fig 1"
for k, (letter, (head, vals)) in enumerate(columns.items(), 1):
    ws.cell(1, k, head)
    for i in range(N if vals is None else len(vals)):
        ws.cell(i + 2, k, f"=E{i + 2}/10" if vals is None else vals[i].item())
book = tmp / "sample.xlsx"
wb.save(book)
decl = tmp / "declared.csv"
decl.write_text("sheet,columns,what,note\nFig 1,H,simulated,model curve in panel c\n")

# openpyxl stores no calculated values, so give the formula column the ones Excel would have stored
sheets = screen.read_sheets(book)
for i in range(N):
    sheets[0].cols[7][i + 2] = float(real[i]) / 10
real_reader, screen.read_sheets = screen.read_sheets, lambda path, want=(): sheets
info, recs, asked = screen.run(book, eng, decl)
screen.read_sheets = real_reader
screen.write(tmp / "sample.html", info, recs, asked)
by = {r.column: r for r in recs}

want = {"A": screen.UNTESTED, "B": screen.MATCH, "C": screen.MATCH, "D": screen.MATCH, "E": screen.MATCH, "F": screen.MATCH,
        "G": screen.NOTHING, "H": screen.DECLARED, "I": screen.UNTESTED, "J": screen.UNTESTED, "K": screen.NOTHING,
        "L": screen.UNTESTED, "M": screen.MATCH}
for c, w in want.items():
    report(by[c].result == w, f"{c} {columns[c][0][:14]:14s} {by[c].result} (want {w}); {screen._result_notes(by[c])[:90]} | {by[c].copies[:60]}")
at = lambda c: [(m["check"], m.get("seed"), m.get("offset")) for m in by[c].matches]
report(at("B") == [("seed", 7, 100)] and at("C") == [("seed", 7, 124)], f"right seed and draw: B {at('B')}, C {at('C')}")
report(at("D") == [("sorted", 11, 5)], f"sorted column found by the sorted check: {at('D')}")
report(by["M"].matches and by["M"].matches[0]["fit"] == N - 2, "edited column: every value but the two changed ones fits")
# E-F is a question, E-G is a formula, and F-G only repeats E-F
report(any(m["with"] == "F" for m in by["E"].matches) and not any(m.get("with") == "G" for c in "EF" for m in by[c].matches)
       and "=E2/10" in by["G"].copies, f"copy E-F questioned, G explained by its formula: {by['G'].copies}")

text = (tmp / "sample.html").read_text()
report(sum("B" in q["columns"] and "C" in q["columns"] for q in asked) == 1, "two columns of one generator run give one question")
report(not any("H" in q["columns"] for q in asked) and by["H"].matches != [], "declared column: match noted, no question")
report(all("raw_files" in q and "instrument" in q["raw_files"] for q in asked), "every question says which raw files would settle it")
report("does not show that data was measured" in text, "report says what 'nothing found' does not mean")
words = [w for w in ("fraud", "fabricat", "fake", "misconduct", "suspicious", "verified", "genuine", "authentic", "certif") if w in text.lower()]
report(not words, f"no words that judge the authors or vouch for the data {words}")
report("<script>" not in text, "text from the file cannot run in the report")

quiet = [screen.Sheet("x", {c: {r + 1: float(v) for r, v in enumerate(np.round(f(30), 4))} for c, f in enumerate(
    [g.standard_normal, g.random, lambda n: g.lognormal(0, 1, n), lambda n: np.cumsum(g.standard_normal(n)), lambda n: g.gamma(3, 1, n)], 1)})
    for _ in range(6)]
n_bad = sum(r.result != screen.NOTHING for r in screen.screen(quiet, eng, {}))
report(n_bad == 0, f"{n_bad} of 30 unrelated columns got anything but 'nothing found'")

long = np.round(g.standard_normal(1000), 4); long[-150:] = np.round(draw(9, 0, 150), 4)
r = screen.screen([screen.Sheet("x", {1: dict(enumerate(map(float, long), 1))})], eng, {}, most=3)[0]
report(r.seed_tested == 400 and "400 of 1000" in screen._result_notes(r), f"long column says how much was tested: {screen._result_notes(r)}")

c = tmp / "x.csv"
with open(c, "w", newline="") as f:
    w = csv.writer(f, delimiter=";"); w.writerow(["id", "value"])
    w.writerows([[f"s{i}", v] for i, v in enumerate(np.round(2 + draw(4, 10, 20), 5))])
_, r, _ = screen.run(c, eng)
report(len(r) == 1 and r[0].result == screen.MATCH and r[0].label == "value", "CSV with semicolons read and matched")

wrong = tmp / "wrong.csv"
for line in ("Fig 9,H,simulated,", "Fig 1,ZZ,simulated,", "Fig 1,H,,", "Fig 1,H8,simulated,"):
    wrong.write_text("sheet,columns,what,note\n" + line + "\n")
    report(stops(lambda: screen.read_declared(wrong, sheets)), f"declaration that points at nothing stops the run: {line}")
report(stops(lambda: screen.read_sheets(book, ["Nope"])) and stops(lambda: screen.read_sheets(tmp / "a.xls")), "unknown sheet or file type stops the run")

print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bad > 0)
