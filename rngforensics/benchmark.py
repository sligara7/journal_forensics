"""Blind benchmark for the publisher screen (req:blind-benchmark).

Build a set of workbooks that mix real measured data with generated data of
rising difficulty, keep the answer key apart, screen the workbooks, then score
the screen's reports against the key.

  python3 -I benchmark.py build  <real-data dir> <ai-scripts dir> <out dir> [--books 30] [--seed 1]
  python3 -I benchmark.py screen <out dir> <seedlib.npz> [--start <startmatch folder>]   (every book; 3 GB, 7 with --start)
  python3 -I benchmark.py score  <out dir>

Levels of generated data (what the column was made with):
  L1  a common seed: 0, 1, 42, 123, 1234, 12345 and 999 (searched by the screen), or 2020, 2023, 2024
      and 31415 (common, but outside the seeds the screen searches)
  L2  a seed picked at random from all 2^31 seeds
  L3  the operating system's randomness (numpy default_rng() with no seed, Python's SystemRandom)
  L4  a searched seed, then changed: drift added, smoothed, mixed with a second column, summed into a walk,
      jittered with fresh noise, put on a log scale, sorted, or partly edited
  L5  the output of data-making scripts written by AI models, asked for "realistic example data"
Real data: public measured datasets (UCI and USGS), as published, plus a few columns derived from them
(unit conversions), which the screen should report as copies and which are not false alarms.

Generated columns copy the size, mean, spread and number of decimals of a real column, and sit under
that real column's header, so a reader of a workbook cannot tell them apart by their look.
The real data and the books are not part of the repository; the key and the scores are.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seedlib  # noqa: E402

SEARCHED = [0, 1, 42, 123, 1234, 12345, 999]
COMMON_UNSEARCHED = [2020, 2023, 2024, 31415]
NORMAL = ["numpy.RandomState.randn", "numpy.default_rng.standard_normal", "python.random.gauss", "R.rnorm", "MATLAB.randn"]
UNIFORM = ["numpy.RandomState.rand", "numpy.default_rng.random", "python.random.random", "R.runif", "MATLAB.rand"]
L4_KINDS = ["drift", "smoothed", "mixed", "walk", "jitter", "log", "sorted", "edited"]
# what the screen says it covers: a log scale, sorted data, and fewer than half the values changed
L4_IN_SCOPE = {"log", "sorted", "edited"}
INDEX_NAMES = {"no", "year", "month", "day", "hour", "id", "rings", "quality", "class"}


# ---------------------------------------------------------------- real data

def _num(s, comma=False):
    s = s.strip().strip('"').strip()
    if comma:
        s = s.replace(",", ".")
    try:
        v = float(s)
    except ValueError:
        return None
    return None if not math.isfinite(v) else v


def _table(path, delim, header=True, names=None, comma=False, missing=(), skip=()):
    """{column name: list of numbers or None}, keeping the text of each number so its decimals are known."""
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.reader(fh, delimiter=delim) if delim != "ws" else (line.split() for line in fh))
    if header:
        names, rows = [h.strip() for h in rows[0]], rows[1:]
    cols = {n: [] for n in names if n and n.lower() not in INDEX_NAMES and n not in skip}
    for row in rows:
        if len(row) < len(names):
            continue
        for n, cell in zip(names, row):
            if n in cols:
                v = _num(cell, comma)
                cols[n].append(None if v is None or v in missing else (v, _decimals(cell, comma)))
    return {n: c for n, c in cols.items() if sum(x is not None for x in c) > 0.8 * len(c) and len(c) >= 50}


def _decimals(cell, comma=False):
    s = cell.strip().strip('"').strip()
    sep = "," if comma else "."
    if "e" in s.lower():
        return 6
    return min(6, len(s.split(sep, 1)[1].rstrip("0"))) if sep in s else 0


def _xlsx_table(path):
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    names = [str(h) for h in rows[0]]
    cols = {n: [] for n in names}
    for row in rows[1:]:
        for n, v in zip(names, row):
            cols[n].append((float(v), _decimals(repr(float(v)))) if isinstance(v, (int, float)) else None)
    return cols


def load_real(d: Path):
    """{dataset name: {column: [(value, decimals) or None]}} from the downloaded public datasets."""
    x = d / "x"
    out = {}
    out["power plant (UCI CCPP)"] = _xlsx_table(x / "combined+cycle+power+plant/CCPP/Folds5x2_pp.xlsx")
    out["air sensors (UCI Air Quality)"] = _table(x / "air+quality/AirQualityUCI.csv", ";", comma=True, missing=(-200.0,),
                                                  skip=("Date", "Time"))
    out["building sensors (UCI Appliances energy)"] = _table(x / "appliances+energy+prediction/energydata_complete.csv", ",",
                                                             skip=("date", "rv1", "rv2"))
    out["red wine chemistry (UCI Wine Quality)"] = _table(x / "wine+quality/winequality-red.csv", ";")
    out["white wine chemistry (UCI Wine Quality)"] = _table(x / "wine+quality/winequality-white.csv", ";")
    feats = [f"{k}_{s}" for s in ("mean", "se", "worst") for k in ("radius", "texture", "perimeter", "area", "smoothness",
             "compactness", "concavity", "concave_points", "symmetry", "fractal_dim")]
    out["cell nuclei (UCI Breast Cancer Wisconsin)"] = _table(x / "breast+cancer+wisconsin+diagnostic/wdbc.data", ",", False,
                                                              ["id", "diagnosis"] + feats)
    out["abalone (UCI Abalone)"] = _table(x / "abalone/abalone.data", ",", False,
                                          ["sex", "length", "diameter", "height", "whole_wt", "shucked_wt", "viscera_wt",
                                           "shell_wt", "rings"])
    out["wheat kernels (UCI Seeds)"] = _table(x / "seeds/seeds_dataset.txt", "ws", False,
                                              ["area", "perimeter", "compactness", "length", "width", "asymmetry", "groove",
                                               "class"])
    for f in sorted((x / "beijing+multi+site+air+quality+data").glob("PRSA_Data_*/PRSA_Data_*.csv"))[:3]:
        out[f"air station {f.name.split('_')[2]} (UCI Beijing)"] = _table(f, ",", missing=(), skip=("wd", "station"))
    out["earthquakes (USGS)"] = _table(d / "quakes.csv", ",", skip=("time", "magType", "net", "id", "updated", "place",
                                                                    "type", "status", "locationSource", "magSource"))
    return {k: v for k, v in out.items() if v}


# ---------------------------------------------------------------- generated data

def _stream(name, seed, length):
    """The raw output of one generator, or None if this machine cannot make it (MATLAB randn needs Blacklight's script)."""
    if name not in seedlib.STREAMS:
        return None
    return np.asarray(seedlib.stream(name, seed, length), float)


def _style(vals):
    v = np.array([a for a, _ in vals])
    return float(v.mean()), float(v.std()) or 1.0, max(d for _, d in vals), float(v.min()), float(v.max())


def _finish(x, dec):
    return [round(float(a), dec) for a in x]


def make_generated(level, templates, n, rng: random.Random):
    """Columns for one sheet: [(values, key entry)], each mimicking one real column of the same sheet size."""
    out = []
    normal = rng.random() < 0.7
    names = [s for s in (NORMAL if normal else UNIFORM) if s in seedlib.STREAMS]
    stream = rng.choice(names)
    if level == "L1":
        seed = rng.choice(SEARCHED + COMMON_UNSEARCHED)
    elif level in ("L2",):
        seed = rng.randrange(0, 2 ** 31)
    elif level == "L4":
        seed = rng.choice(SEARCHED)
    else:
        seed = None
    reseed = level in ("L1", "L2", "L4") and rng.random() < 0.2          # np.random.seed(s) before every column
    kind = rng.choice(L4_KINDS) if level == "L4" else ""
    k = len(templates)
    if level == "L3":
        if rng.random() < 0.5:
            g = np.random.default_rng()
            raw = g.standard_normal(k * n) if normal else g.random(k * n)
            stream = "numpy.default_rng() with no seed"
        else:
            g = random.SystemRandom()
            raw = np.array([g.gauss(0, 1) if normal else g.random() for _ in range(k * n)])
            stream = "random.SystemRandom()"
    else:
        raw = _stream(stream, seed, n if reseed else k * n + n)
    base = raw[:n].copy()
    for j, tpl in enumerate(templates):
        x = raw[:n] if reseed else raw[j * n:(j + 1) * n]
        offset = 0 if reseed else j * n
        mean, sd, dec, lo, hi = _style(tpl)
        if kind == "drift":
            x = x + rng.uniform(0.5, 2.0) * rng.choice([-1, 1]) * np.linspace(0, 1, n) * (1 if normal else 0.3)
        elif kind == "smoothed":
            phi, y = rng.uniform(0.3, 0.8), np.empty(n)
            for i in range(n):
                y[i] = x[i] + (phi * y[i - 1] if i else 0)
            x = y
        elif kind == "mixed" and j:
            r = rng.uniform(0.4, 0.9)
            x = r * base + math.sqrt(1 - r * r) * x
        elif kind == "walk":
            x = np.cumsum(x - (0 if normal else 0.5))
        elif kind == "jitter":
            x = x + np.random.default_rng().standard_normal(n) * rng.uniform(0.05, 0.3) * (1 if normal else 0.3)
        elif kind == "edited":
            idx = rng.sample(range(n), max(1, int(n * rng.uniform(0.1, 0.4))))
            x = x.copy()
            fresh = np.random.default_rng()
            x[idx] = fresh.standard_normal(len(idx)) if normal else fresh.random(len(idx))
        sx = x.std() or 1.0
        if kind == "log" and mean > 0 and lo > 0:
            s = min(1.0, math.log(max(hi / lo, 1.01)) / 4)
            vals = np.exp(math.log(mean) - s * s / 2 + s * (x - x.mean()) / sx)
        elif normal:
            vals = mean + sd * (x - x.mean()) / sx if kind in ("drift", "smoothed", "mixed", "walk", "jitter") else mean + sd * x
        else:
            vals = lo + (hi - lo) * ((x - x.min()) / ((x.max() - x.min()) or 1) if kind in ("drift", "smoothed", "walk", "jitter") else x)
        if kind == "sorted":
            vals = np.sort(vals)
        if dec == 0 and sd < 20:          # small whole numbers: a script writer would keep two decimals
            dec = 2
        out.append((_finish(vals, dec), {"level": level, "stream": stream, "seed": seed, "offset": offset,
                                         "reseeded": reseed, "change": kind, "decimals": dec}))
    return out


# ---------------------------------------------------------------- AI-written scripts

def run_ai_scripts(ai_dir: Path, work: Path):
    """[(model, script, header, columns)] from running each script once into work/."""
    out = []
    for script in sorted(ai_dir.glob("*/exp*.py")):
        model = script.parent.name
        dest = work / f"{model}_{script.stem}.csv"
        subprocess.run([sys.executable, "-I", str(script), str(dest)], check=True, cwd=work, timeout=120)
        with open(dest, newline="") as fh:
            rows = list(csv.reader(fh))
        header, body = rows[0], rows[1:]
        cols = []
        for c, name in enumerate(header):
            vals = [_num(r[c]) if c < len(r) else None for r in body]
            if sum(v is not None for v in vals) >= 0.8 * len(vals):
                cols.append((name, [r[c] if c < len(r) else "" for r in body], vals))
        seeded = re.search(r"default_rng\((\d+)\)|seed\((\d+)\)", script.read_text())
        out.append((model, script.name, seeded.group(1) or seeded.group(2) if seeded else None, cols))
    return out


# ---------------------------------------------------------------- building books

def _letter(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


SHEET_NAMES = ["Fig1", "Fig2a", "Fig2b", "Fig3", "Fig4c", "Fig5", "Table1", "Table2", "S1", "S2", "S3", "Raw", "Data",
               "Sheet1", "Sheet2", "ED Fig1", "Source data"]


def build(real_dir, ai_dir, out, books=30, seed=1):
    rng = random.Random(seed)
    np.random.seed(seed)
    out = Path(out)
    (out / "books").mkdir(parents=True, exist_ok=True)
    (out / "ai_runs").mkdir(exist_ok=True)
    real = load_real(Path(real_dir))
    ai = run_ai_scripts(Path(ai_dir), out / "ai_runs")
    rng.shuffle(ai)
    import openpyxl

    def real_window(n, want):
        name = rng.choice(sorted(k for k, t in real.items() if min(map(len, t.values())) > n + 10))
        table = real[name]
        cols = [c for c in table if len(table[c]) > n + 10]
        start = rng.randrange(0, min(len(table[c]) for c in cols) - n)
        cols = rng.sample(cols, min(want, len(cols)))
        return name, start, [(c, table[c][start:start + n]) for c in cols]

    # sheet kinds: plenty of real sheets, so the false-question rate is measured on many columns
    plan = []
    for b in range(books):
        plan.append(["real"] + [rng.choices(["real", "L1", "L2", "L3", "L4", "spliced"], [30, 14, 10, 10, 26, 10])[0]
                                for _ in range(rng.randint(1, 3))])
    for i, item in enumerate(ai):           # one AI-made sheet in each of the first books
        plan[i % books].append(("L5", item))
    key = {"seed": seed, "streams": [s for s in NORMAL + UNIFORM if s in seedlib.STREAMS], "books": {}}
    for b, kinds in enumerate(plan):
        rng.shuffle(kinds)
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        names = rng.sample(SHEET_NAMES, len(kinds))
        bkey = {}
        for sname, kind in zip(names, kinds):
            ws = wb.create_sheet(sname)
            skey = {}
            if isinstance(kind, tuple):
                model, script, ai_seed, cols = kind[1]
                for c, (h, texts, vals) in enumerate(cols):
                    ws.cell(1, c + 1, h)
                    for r, (t, v) in enumerate(zip(texts, vals)):
                        if v is not None:
                            ws.cell(r + 2, c + 1, int(v) if re.fullmatch(r"[+-]?\d+", t.strip()) else v)
                    skey[_letter(c)] = {"level": "L5", "model": model, "script": script, "seed": ai_seed, "header": h}
            else:
                n = rng.choice([12, 16, 20, 24, 30, 40, 48, 60, 80, 96, 120, 150, 200, 300])
                src, start, cols = real_window(n, rng.randint(3, 8))
                columns = []          # (header, [value or None], key)
                if kind in ("real", "spliced"):
                    for h, vals in cols:
                        columns.append((h, [None if v is None else v[0] for v in vals],
                                        {"level": "real", "source": src, "rows": f"{start + 2}-{start + n + 1}", "header": h}))
                    if kind == "real" and rng.random() < 0.3:          # a unit conversion beside its column
                        j = rng.randrange(len(cols))
                        h, vals = cols[j]
                        a, bb = rng.choice([(0, 1000), (0, 0.001), (32, 1.8), (273.15, 1), (0, 2.54), (0, 100)])
                        dec = max(d for v in vals if v for _, d in [v]) + rng.choice([0, 1, 2])
                        columns.insert(j + 1, (h + " (converted)", [None if v is None else round(a + bb * v[0], dec) for v in vals],
                                               {"level": "real-derived", "from": _letter(j), "a": a, "b": bb}))
                    if kind == "spliced":       # one made-up column among real ones (a fabricated replicate)
                        tpl = [v for v in rng.choice(cols)[1] if v is not None]
                        lvl = rng.choice(["L1", "L1", "L2", "L3"])
                        (vals, k), = make_generated(lvl, [tpl], n, rng)
                        k["spliced"] = True
                        columns.insert(rng.randrange(len(columns) + 1), (rng.choice(cols)[0] + " rep", vals, k))
                else:
                    tpls = [[v for v in vals if v is not None] for _, vals in cols]
                    tpls = [t if len(t) >= 2 else [(0.0, 2), (1.0, 2)] for t in tpls]
                    for (h, _), (vals, k) in zip(cols, make_generated(kind, tpls, n, rng)):
                        columns.append((h, vals, {**k, "mimics": src, "header": h}))
                for c, (h, vals, k) in enumerate(columns):
                    ws.cell(1, c + 1, h)
                    for r, v in enumerate(vals):
                        if v is not None:
                            ws.cell(r + 2, c + 1, int(v) if float(v).is_integer() and abs(v) < 1e15 else float(v))
                    skey[_letter(c)] = k
            bkey[sname] = skey
        book = f"book{b + 1:02d}"
        wb.save(out / "books" / f"{book}.xlsx")
        key["books"][book] = bkey
    (out / "key.json").write_text(json.dumps(key, indent=1))
    n = sum(len(s) for b in key["books"].values() for s in b.values())
    print(f"{books} books, {n} columns, key in {out / 'key.json'}")


# ---------------------------------------------------------------- screening

def screen_all(out, library, start=None, fast=False):
    """Run the publisher screen on every book, loading the index once. A book with a report already is skipped."""
    import time
    import matcher
    import screen
    out = Path(out)
    (out / "reports").mkdir(exist_ok=True)
    names, data = seedlib.load(library)
    import startmatch
    eng = screen.Engine(names, data, matcher.DeepIndex(names), startmatch.StartIndex(start) if start else None,
                        fast=fast)
    for book in sorted((out / "books").glob("*.xlsx")):
        rep = out / "reports" / f"{book.stem}.html"
        if rep.with_suffix(".json").exists():
            continue
        t = time.time()
        info, records, asked = screen.run(book, eng)
        screen.write(rep, info, records, asked)
        print(f"{book.stem}: {len(records)} columns, {len(asked)} questions, {time.time() - t:.0f} s", flush=True)


# ---------------------------------------------------------------- scoring

def _group(k):
    lv = k["level"]
    if lv == "L1":
        return "L1 common seed, searched" if k["seed"] in SEARCHED else "L1 common seed, not searched"
    if lv == "L4":
        return f"L4 {'in scope' if k['change'] in L4_IN_SCOPE else 'out of scope'}: {k['change']}"
    if lv == "L5":
        return f"L5 AI script ({k['model']}, {'seed ' + k['seed'] if k['seed'] else 'no seed'})"
    return {"L2": "L2 random seed", "L3": "L3 operating-system randomness", "real": "real", "real-derived": "real, unit conversion"}[lv]


ORDER = ["real", "real, unit conversion", "L1 common seed, searched", "L1 common seed, not searched", "L2 random seed",
         "L3 operating-system randomness"]


def score(out):
    out = Path(out)
    key = json.loads((out / "key.json").read_text())
    rows, books = [], []
    for book, sheets in key["books"].items():
        rep = out / "reports" / f"{book}.json"
        if not rep.exists():
            print(f"missing report: {rep}")
            continue
        r = json.loads(rep.read_text())
        rec = {(c["sheet"], c["column"]): c for c in r["columns"]}
        asked = {}
        for q in r["questions"]:
            kind = "copy" if "repeats another" in q["finding"] or "appear more than once" in q["finding"] else "seed"
            for c in q["columns"]:
                asked.setdefault((q["sheet"], c), set()).add(kind)
        real_only = all(k["level"] in ("real", "real-derived") for s in sheets.values() for k in s.values())
        nq = {"seed": 0, "copy": 0}
        for q in r["questions"]:
            ks = [sheets.get(q["sheet"], {}).get(c, {"level": "?"}) for c in q["columns"]]
            if all(k["level"] in ("real", "real-derived") for k in ks):
                nq["copy" if "repeats another" in q["finding"] or "appear more" in q["finding"] else "seed"] += 1
        books.append({"book": book, "real_only": real_only, "questions": len(r["questions"]),
                      "questions_on_real_seed": nq["seed"], "questions_on_real_copy": nq["copy"]})
        for sheet, cols in sheets.items():
            for col, k in cols.items():
                c = rec.get((sheet, col))
                kinds = asked.get((sheet, col), set())
                seed_hit = bool(c and any(m["check"] != "copies" for m in c["matches"]))
                rows.append({"book": book, "sheet": sheet, "column": col, "group": _group(k), "level": k["level"],
                             "result": c["result"] if c else "not read", "seed_match": seed_hit,
                             "seed_question": "seed" in kinds, "copy_question": "copy" in kinds,
                             "right_seed": bool(c and any(m.get("seed") == k.get("seed") for m in c["matches"]
                                                         if m["check"] != "copies")),
                             "found": [f"{m.get('stream')} seed {m.get('seed')}" for m in (c["matches"] if c else [])
                                       if m["check"] != "copies"]})
    with open(out / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    order = ORDER + sorted(g for g in groups if g not in ORDER)
    lines = ["| Data | Columns | Could not be tested | Seed match (of tested) | Any question | Copy question |",
             "|---|---|---|---|---|---|"]
    summary = {}
    for g in order:
        rs = groups.get(g)
        if not rs:
            continue
        tested = [r for r in rs if r["result"] != "could not be tested"]
        hit = sum(r["seed_match"] for r in tested)
        anyq = sum(r["seed_question"] or r["copy_question"] for r in rs)
        cq = sum(r["copy_question"] for r in rs)
        summary[g] = {"columns": len(rs), "untested": len(rs) - len(tested), "seed_match": hit, "tested": len(tested),
                      "any_question": anyq, "copy_question": cq}
        lines.append(f"| {g} | {len(rs)} | {len(rs) - len(tested)} | {hit} of {len(tested)} | {anyq} | {cq} |")
    ro = [b for b in books if b["real_only"]]
    tail = [f"Books: {len(books)}; with only real data: {len(ro)}, of which {sum(b['questions'] > 0 for b in ro)} got a question.",
            f"Questions whose columns are all real: {sum(b['questions_on_real_seed'] for b in books)} about a generator, "
            f"{sum(b['questions_on_real_copy'] for b in books)} about copies."]
    (out / "scores.json").write_text(json.dumps({"groups": summary, "books": books}, indent=1))
    text = "\n".join(lines + [""] + tail)
    (out / "scores.md").write_text(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("real"); b.add_argument("ai"); b.add_argument("out")
    b.add_argument("--books", type=int, default=30); b.add_argument("--seed", type=int, default=1)
    r = sub.add_parser("screen")
    r.add_argument("out"); r.add_argument("library"); r.add_argument("--start")
    r.add_argument("--fast", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.real, a.ai, a.out, a.books, a.seed)
    elif a.cmd == "screen":
        screen_all(a.out, a.library, a.start, a.fast)
    else:
        score(a.out)


if __name__ == "__main__":
    main()
