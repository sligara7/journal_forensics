"""Screen one submitted spreadsheet and write a report a journal editor can act on.

For every column of numbers it runs three exact checks:
  seed     the values, in order, against the output of common random-number generators (matcher.py)
  sorted   the same for values that were sorted or shuffled (sortmatch.py)
  copies   the columns of each sheet against each other (selfmatch.py)

and gives one result per column (req:publisher-screen):
  match found            a check matched, and the authors had not declared the column
  nothing found          the generator checks could run and matched nothing. NOT proof that the data was measured
  could not be tested    too short, too coarsely rounded, too few different values, or evenly spaced
  declared               the authors said it is simulated, jittered or a placeholder; matches are noted, not questioned

Each match comes with a neutral question for the authors and the raw files that would settle it
(req:raw-files-when-questioned). The report says what matched, never why (req:no-intent-claims).

usage: python3 -I screen.py <file.xlsx|file.csv> <seedlib.npz> <report.html>
                            [--declared declared.csv] [--sheets "A,B"] [--max-blocks 3]

declared.csv has the header  sheet,columns,what,note  and rows such as  Fig2,B-D,simulated,"model output".
Also writes <report>.json. Needs about 3 GB of memory; allow 10 to 25 seconds per column.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import html
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this code folder only

import numpy as np
from openpyxl.utils import column_index_from_string, get_column_letter

import matcher
import run_workbook
import seedlib
import selfmatch
import sortmatch
import startmatch

MATCH, NOTHING, UNTESTED, DECLARED = "match found", "nothing found", "could not be tested", "declared"
SORT_MAX = 2000                                # longest run put through the sorted check, which slows with length
COPY_WORK = 4e9          # most value comparisons the copy check may make per sheet; longer sheets are cut


# ---------------------------------------------------------------- reading

@dataclass
class Sheet:
    name: str
    cols: dict                                     # column number -> {row number: value}
    formulas: dict = field(default_factory=dict)   # column number -> {row number: formula text}

    def label(self, c, first_row):
        """Nearest text above the numbers, on one line."""
        for r in range(first_row - 1, 0, -1):
            v = self.cols[c].get(r)
            if isinstance(v, str) and v.strip():
                return " ".join(v.split())[:80]
        return ""


def _number(text):
    """A CSV cell as a number, or the text itself."""
    s = text.strip()
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?(\d+\.\d*|\.\d+|\d+(?=[eE]))([eE][+-]?\d+)?", s):
        return float(s)
    return s or None


def read_sheets(path, want=()):
    path = Path(path)
    if path.suffix.lower() in (".csv", ".tsv", ".txt"):
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
            text = f.read()
        try:
            dialect = csv.Sniffer().sniff(text[:20000], delimiters=",;\t")
        except csv.Error:
            dialect = "excel"
        cols = {}
        for r, row in enumerate(csv.reader(text.splitlines(), dialect), 1):
            for c, v in enumerate(row, 1):
                cols.setdefault(c, {})[r] = _number(v)
        return [Sheet(path.stem, cols)]
    if path.suffix.lower() not in (".xlsx", ".xlsm"):
        raise SystemExit(f"cannot read {path.suffix or 'this file type'}: save it as .xlsx or .csv first")
    import openpyxl
    sheets = {}
    for data_only in (True, False):
        wb = openpyxl.load_workbook(path, read_only=True, data_only=data_only)
        names = [ws.title for ws in wb.worksheets]
        missing = [w for w in want if w not in names]
        if missing:
            raise SystemExit(f"no sheet named {missing}; the file has {names}")
        for ws in wb.worksheets:
            if want and ws.title not in want:
                continue
            sh = sheets.setdefault(ws.title, Sheet(ws.title, {}))
            for r, row in enumerate(ws.iter_rows(values_only=True), 1):
                for c, v in enumerate(row, 1):
                    if data_only:
                        sh.cols.setdefault(c, {})[r] = v
                    elif isinstance(v, str) and v.startswith("="):
                        sh.formulas.setdefault(c, {})[r] = v
        wb.close()
    return list(sheets.values())


def read_declared(path, sheets):
    """{(sheet, column number): 'what: note'}. An entry that points at nothing stops the run."""
    out, names = {}, {s.name: s for s in sheets}
    if not path:
        return out
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            row = {(k or "").strip().lower(): (v or "").strip() if isinstance(v, str) else "" for k, v in row.items()}
            m = re.fullmatch(r"([A-Za-z]{1,3})(?:\s*[-:]\s*([A-Za-z]{1,3}))?", row.get("columns", ""))
            if row.get("sheet") not in names or not m or not row.get("what"):
                raise SystemExit(f"declared file, line {i}: needs a sheet of this file, columns like B or B-D, and what they are")
            lo, hi = (column_index_from_string((g or m[1]).upper()) for g in m.groups())
            for c in range(lo, hi + 1):
                if c not in names[row["sheet"]].cols:
                    raise SystemExit(f"declared file, line {i}: sheet {row['sheet']} has no column {get_column_letter(c)}")
                out[row["sheet"], c] = row["what"] + (f": {row['note']}" if row.get("note") else "")
    return out


# ---------------------------------------------------------------- checks

class Engine:
    """The generator library, ready to search."""

    def __init__(self, names, data, deep, start=None, fast=False):
        self.names, self.data, self.deep = [str(n) for n in names], data, deep
        self.index = matcher.Index(data)
        self.streams = sortmatch.Streams(names, data, deep)
        self.fast = fast              # fast mode: rank-order lookup and short chunks only; no sorted check
        self.ordinals = None
        if fast:
            import ordinal
            self.ordinals = {"library": ordinal.OrdinalIndex(self.index), "deep": ordinal.OrdinalIndex(deep)}
        self.start = start            # startmatch.StartIndex, or None
        self.done = {}
        self.sheet_seeds = []         # (stream, seed) found at a stream's start in the sheet being screened
        self._followers = {}

    def from_start(self, x, steps, orig, h):
        if self.start is None:
            return None
        return self._once("start", x, h, lambda: startmatch.match(x, steps, self.start, orig=orig))

    def follow(self, x, steps, orig, h):
        """The column anywhere in the streams of seeds found at a stream's start in this sheet."""
        best = None
        for stream, seed in self.sheet_seeds:
            if (stream, seed) not in self._followers:
                self._followers[(stream, seed)] = matcher.DeepIndex([stream], seeds=(seed,))
                self._followers[(stream, seed)].source = "follow"
            m = self._once(("follow", stream, seed), x, h, lambda: matcher.match(
                x, steps, [stream], None, self._followers[(stream, seed)], orig=orig))
            if m and m.flagged and (best is None or m.strength > best.strength):
                best = m
        return best

    def windows(self, n):
        return sum(max(0, m - n + 1) * F.shape[0] for src in (self.index, self.deep)
                   for _, _, m, _, F, _, _, _ in src.parts)

    def possible(self, x, h):
        """Strength a fit of every value would have. Below the threshold the column cannot be tested."""
        return matcher.strength(x.size, None, float(x.std()), self.windows(x.size), h=h)

    def _once(self, kind, x, h, search):
        key = (kind, x.tobytes(), h.tobytes())
        if key not in self.done:
            self.done[key] = search()
        return self.done[key]

    def in_order(self, x, steps, orig, h):
        if self.fast:
            return self._once("fast", x, h, lambda: matcher.match_fast(
                x, steps, self.names, self.index, self.deep, orig=orig, ordinals=self.ordinals))
        return self._once("order", x, h, lambda: matcher.match(
            x, steps, self.names, self.data, self.index, deep=self.deep, orig=orig))

    def sorted(self, x, h):
        o = np.argsort(x, kind="stable")
        return self._once("sorted", x[o], h[o], lambda: sortmatch.match_sorted(x[o], h[o], self.streams))


@dataclass
class Column:
    sheet: str
    column: str
    label: str
    rows: str
    values: int                  # numbers in the column
    seed_tested: int = 0         # of them, put through the in-order search
    sorted_tested: int = 0
    why_not: str = ""
    copies: str = "none found"
    declared: str = ""
    matches: list = field(default_factory=list)
    result: str = ""


def _tolerances(steps, orig):
    return np.maximum(steps / 2, 8 * matcher.EPS * np.maximum(1.0, np.abs(orig)))


def _testable(cells, eng):
    """[(form, x, steps, orig, h)] the search could flag, and the reason if there are none."""
    x = np.array(cells, float)
    if np.unique(x).size < 5:
        return [], "fewer than 5 different values"
    if selfmatch.is_index_like(x):
        return [], "evenly spaced, like time points or row numbers"
    ok = []
    for form, x, steps, orig in run_workbook.forms(cells):
        h = _tolerances(steps, orig)
        if np.isfinite(x).all() and np.unique(x).size >= 5 and eng.possible(x, h) >= matcher.FLAG_STRENGTH:
            ok.append((form, x, steps, orig, h))
    return ok, "" if ok else "too few values for how coarsely they are rounded"


def _blocks(n, most):
    """Starts of at most `most` blocks, spread over the run; a short tail is left to its neighbour."""
    starts = [b for b in range(0, n, run_workbook.BLOCK) if n - b >= run_workbook.MIN_N]
    if len(starts) > most:
        starts = [starts[i] for i in np.unique(np.linspace(0, len(starts) - 1, most).round().astype(int))]
    return starts


def check_generators(sheet, c, eng, most):
    cells = sheet.cols[c]
    numeric = [r for r, v in cells.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    out = Column(sheet.name, get_column_letter(c), sheet.label(c, min(numeric)),
                 f"{min(numeric)}-{max(numeric)}", len(numeric))
    found_runs = run_workbook.runs([cells.get(r) for r in range(1, max(cells) + 1)])
    if not found_runs:
        out.why_not = f"no {run_workbook.MIN_N} numbers in a row"
    for start, run in found_runs:
        hit = False
        for b0 in _blocks(len(run), most):
            block = run[b0:b0 + run_workbook.BLOCK]
            ok, why = _testable(block, eng)
            out.why_not = out.why_not or why
            out.seed_tested += len(block) if ok else 0
            for form, x, steps, orig, h in ok:
                m = eng.in_order(x, steps, orig, h)
                if not (m and m.flagged):
                    m = eng.follow(x, steps, orig, h) or m
                if not (m and m.flagged) and b0 == 0:
                    s = eng.from_start(x, steps, orig, h)
                    if s and s.flagged:
                        m = s
                        if (str(s.stream), s.seed) not in eng.sheet_seeds:
                            eng.sheet_seeds.append((str(s.stream), s.seed))
                if m and m.flagged:
                    row0 = start + 1 + b0
                    out.matches.append({"check": "seed", "rows": f"{row0}-{row0 + len(block) - 1}", "form": form,
                                        "stream": str(m.stream), "seed": m.seed, "offset": m.offset, "stride": m.stride,
                                        "a": m.a, "b": m.b, "fit": m.k, "of": m.n, "strength": m.strength,
                                        "found_by": m.source, "same_output": seedlib.same_output(str(m.stream), m.seed)})
                    hit = True
                    break                       # one form explains the block
        if hit or len(run) > SORT_MAX or eng.fast:
            continue
        ok, _ = _testable(run, eng)
        counted = False
        for form, x, steps, orig, h in ok:
            m = eng.sorted(x, h)
            counted |= m.testable
            if m.flagged:
                out.matches.append({"check": "sorted", "rows": f"{start + 1}-{start + len(run)}", "form": form,
                                    "stream": m.stream, "seed": m.seed, "offset": m.offset, "stride": m.stride,
                                    "a": m.a, "b": m.b, "fit": m.n, "of": m.n, "strength": m.strength,
                                    "same_output": seedlib.same_output(m.stream, m.seed)})
                break
        out.sorted_tested += len(run) if counted else 0
    return out


def _explained(sheet, target, source, rows):
    """The formula, if most of these cells of `target` are calculated from column `source`."""
    f = [sheet.formulas.get(target, {}).get(r, "") for r in rows]
    ref = re.compile(rf"(?<![A-Z$!])\$?{get_column_letter(source)}\$?\d")
    hits = [s for s in f if ref.search(s.upper())]
    return hits[0] if len(hits) > len(f) / 2 else ""


def check_copies(sheet, columns):
    """Adds copy matches to the Column records of one sheet."""
    cols = [c for c in sheet.cols if get_column_letter(c) in columns]
    if not cols:
        return
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    last = max(r for c in cols for r, v in sheet.cols[c].items() if number(v))
    rows = min(last, max(60, int((COPY_WORK / len(cols) ** 2) ** 0.5)))
    table = np.full((rows, len(cols)), np.nan)
    steps = np.ones(len(cols))
    for k, c in enumerate(cols):
        vals = {r: v for r, v in sheet.cols[c].items() if number(v) and r <= rows}
        for r, v in vals.items():
            table[r - 1, k] = v
        if vals:
            steps[k] = matcher.infer_step([repr(v) for v in vals.values()])
    usable = set(selfmatch.usable_columns(table, steps))
    for k, c in enumerate(cols):
        rec = columns[get_column_letter(c)]
        if k not in usable:
            rec.copies = "not checked: constant, evenly spaced or too few values"
        elif rows < last:
            rec.copies = f"none found in rows 1-{rows} (the rest was not checked)"
        if np.isfinite(table[:, k]).sum() < selfmatch.MIN_LEN:
            rec.copies = "not checked: constant, evenly spaced or too few values"
    found = selfmatch.find_copies(table, steps)
    span = lambda r0, m: range(r0 + 1, r0 + 1 + m.length)
    partners, formulas = {}, {}                    # column -> columns it matches; -> {its source: formula}
    for m in found:
        a, b = cols[m.source_col], cols[m.copy_col]
        if m.flagged:
            partners.setdefault(a, set()).add(b); partners.setdefault(b, set()).add(a)
            for target, source, r0 in ((b, a, m.copy_row), (a, b, m.source_row)):
                if f := _explained(sheet, target, source, span(r0, m)):
                    formulas.setdefault(target, {})[source] = f
    for m in found:
        a, b = cols[m.source_col], cols[m.copy_col]
        ra, rb = columns[get_column_letter(a)], columns[get_column_letter(b)]
        if not m.flagged:
            for rec in (ra, rb):
                if rec.copies.startswith("none found"):
                    rec.copies = "could not tell: columns here are too alike, or the stretch is too short"
            continue
        formula = formulas.get(b, {}).get(a) or formulas.get(a, {}).get(b)
        if not formula:
            # a column calculated from E repeats E's matches; E's own are the ones to ask about
            formula = next((f for x, y in ((a, b), (b, a)) for src, f in formulas.get(x, {}).items()
                            if y in partners.get(src, ())), "")
        sides = ((ra, rb, m.source_row, m.copy_row), (rb, ra, m.copy_row, m.source_row))
        for rec, other, mine, theirs in sides[:1] if a == b else sides:       # within one column: one entry
            if formula:
                mine_f = formulas.get(column_index_from_string(rec.column))
                if mine_f and rec.copies != "match":
                    rec.copies = f"calculated in the sheet ({next(iter(mine_f.values()))[:40]})"
                continue
            rec.copies = "match"
            rec.matches.append({"check": "copies", "rows": f"{mine + 1}-{mine + m.length}", "with": other.column,
                                "with_rows": f"{theirs + 1}-{theirs + m.length}", "kind": m.kind, "strength": m.strength,
                                "a": m.a, "b": m.b, "source": ra.column, "length": m.length, "max_difference": m.max_resid})


def screen(sheets, eng, declared, most=3, say=lambda s: None):
    """[Column] for every column that holds a number."""
    out = []
    for sh in sheets:
        records = {}
        eng.sheet_seeds = []
        for c in sorted(sh.cols):
            if any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in sh.cols[c].values()):
                t = time.time()
                rec = check_generators(sh, c, eng, most)
                rec.declared = declared.get((sh.name, c), "")
                records[rec.column] = rec
                say(f"{sh.name}!{rec.column}: {len(rec.matches)} generator match(es), {time.time() - t:.0f}s")
        if eng.sheet_seeds:       # a seed found at a stream's start: look again at the columns before it
            for c in sorted(sh.cols):
                letter = get_column_letter(c)
                if letter in records and not records[letter].matches:
                    rec = check_generators(sh, c, eng, most)
                    rec.declared = records[letter].declared
                    records[letter] = rec
        check_copies(sh, records)
        for rec in records.values():
            rec.result = (DECLARED if rec.declared else MATCH if rec.matches else
                          NOTHING if rec.seed_tested or rec.sorted_tested else UNTESTED)
            out.append(rec)
    return out


# ---------------------------------------------------------------- report

GENERATOR = {"numpy.RandomState.randn": "NumPy randn", "numpy.RandomState.rand": "NumPy rand",
             "numpy.default_rng.standard_normal": "NumPy default_rng standard_normal",
             "numpy.default_rng.random": "NumPy default_rng random", "python.random.gauss": "Python random.gauss",
             "python.random.random": "Python random.random", "R.rnorm": "R rnorm", "R.runif": "R runif",
             "MATLAB.rand": "MATLAB rand", "MATLAB.randn": "MATLAB randn"}


def chance(strength):
    """Match strength in words. Past 1 in 10^30 the digits mean nothing to a reader."""
    if strength >= 30:
        return "far less than 1 in 10^30"
    return f"about 1 in 10^{int(strength)}"


def _list(items):
    items = list(dict.fromkeys(items))
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _named(recs):
    shown = [f"{r.column}" + (f" (“{r.label}”)" if r.label else "") for r in recs]
    return ("Column " if len(recs) == 1 else "Columns ") + _list(shown)


def questions(records):
    """[{sheet, columns, finding, question, raw_files}] for matches in columns the authors had not declared."""
    out, by_seed, copied = [], {}, {}
    for rec in records:
        if rec.result != MATCH:
            continue
        for m in rec.matches:
            if m["check"] == "copies":
                copied.setdefault(rec.sheet, []).append((rec, m))
            else:
                by_seed.setdefault((rec.sheet, m["stream"], m["seed"]), []).append((rec, m))
    for (sheet, stream, seed), hits in by_seed.items():
        recs = list({id(r): r for r, _ in hits}.values())
        same = seedlib.same_output(stream, seed)
        source = f"{GENERATOR.get(stream, stream)}, started from seed {seed}"
        for s in same:
            name, _, other = s.partition(" seed ")
            source += f" (or {GENERATOR.get(name, name)} from seed {other}, which gives the same numbers)"
        fit, of = sum(m["fit"] for _, m in hits), sum(m["of"] for _, m in hits)
        how = " on a log scale" if all(m["form"] == "log" for _, m in hits) else ""
        order = " once their order is ignored" if all(m["check"] == "sorted" for _, m in hits) else ""
        one = len(recs) == 1
        out.append({
            "sheet": sheet, "columns": [r.column for r in recs],
            "finding": f"{_named(recs)}: {fit} of the {of} values in the matching rows equal numbers from a computer "
                       f"random-number generator, {source}, after scaling and shifting{how}{order}. Each of those agrees to all "
                       f"the digits given. The chance of this happening by accident is {chance(min(m['strength'] for _, m in hits))}"
                       + ("." if one else " for each column, at most."),
            "question": f"How were the values in {'this column' if one else 'these columns'} produced? If they are simulated, "
                        "jittered for plotting, or placeholders, please say so in the paper or supply the intended data.",
            "raw_files": f"If they were measured, please send the files the instrument or recording software wrote for "
                         f"{'it' if one else 'them'}, as first saved and before any spreadsheet work, with the key that links "
                         f"each file to its row ({_list([f'{r.column}: rows ' + _list([m['rows'] for q, m in hits if q is r]) for r in recs])})."})
    for sheet, hits in copied.items():
        parent = {}

        def root(x):
            while parent.setdefault(x, x) != x:
                x = parent[x]
            return x
        for rec, m in hits:
            parent[root(m["with"])] = root(rec.column)
        groups = {}
        for rec, m in hits:
            groups.setdefault(root(rec.column), []).append((rec, m))
        for g in groups.values():
            mine = {rec.column: rec for rec, _ in g}
            names = list(dict.fromkeys([rec.column for rec, _ in g] + [m["with"] for _, m in g]))
            pairs, seen = [], set()
            for rec, m in g:
                key = frozenset(((rec.column, m["rows"]), (m["with"], m["with_rows"])))
                if key not in seen:
                    seen.add(key)
                    other = m["with"] if m["source"] == rec.column else rec.column
                    how = (("the same values" if m["max_difference"] < 1e-9 * max(1, abs(m["b"])) else "the same to within rounding")
                           if m["kind"] == "exact"
                           else f"{other} = {m['a']:.6g} + {m['b']:.6g} × {m['source']}")
                    pairs.append(f"{rec.column} rows {m['rows']} and {m['with']} rows {m['with_rows']} ({how})")
            more = f", and {len(pairs) - 12} more pairs" if len(pairs) > 12 else ""
            out.append({
                "sheet": sheet, "columns": names,
                "finding": f"{_named([mine[n] for n in names if n in mine])}: "
                           + ("the same numbers appear more than once: " if all(m["kind"] == "exact" for _, m in g)
                              else "one column repeats another, the same or scaled and shifted: ") + "; ".join(pairs[:12]) + more + ". The chance of this for separate measurements is "
                           + chance(min(m["strength"] for _, m in g)) + ("." if len(pairs) == 1 else ", at most."),
                "question": "Are these meant to be the same numbers, for example one control or one set of doses shown twice, "
                            "or one column calculated from another? If so, please say so in the sheet or the legend.",
                "raw_files": "If they are separate measurements, please send the files the instrument or recording software "
                             "wrote for each of these columns, as first saved, with the key that links each file to its column."})
    return out


def _result_notes(rec):
    notes = []
    if rec.declared:
        notes.append(f"Authors: {rec.declared}.")
    for m in rec.matches:
        if m["check"] == "copies":
            notes.append(f"Rows {m['rows']} match column {m['with']}, rows {m['with_rows']}.")
        else:
            notes.append(f"Rows {m['rows']}: {m['fit']} of {m['of']} values match {GENERATOR.get(m['stream'], m['stream'])}, "
                         f"seed {m['seed']}" + (", order ignored." if m["check"] == "sorted" else f", from draw {m['offset'] + 1}."))
    if not rec.seed_tested and rec.why_not:
        notes.append(rec.why_not[0].upper() + rec.why_not[1:] + ".")
    elif rec.seed_tested < rec.values:
        notes.append(f"{rec.seed_tested} of {rec.values} values tested in order.")
    return " ".join(notes)


STYLE = """body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1c1c1c;background:#fff}
h1{font-size:1.6rem}h2{font-size:1.2rem;margin-top:2rem}table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{text-align:left;vertical-align:top;padding:.35rem .6rem;border-bottom:1px solid #ddd}th{border-bottom:2px solid #888}
.q{border:1px solid #bbb;border-radius:6px;padding:.2rem 1rem;margin:1rem 0}.note{background:#f3f3f3;padding:.6rem 1rem;border-radius:6px}
.m{font-weight:600}.wide{overflow-x:auto}code{overflow-wrap:anywhere}"""


def to_html(info, records, asked):
    e = lambda s: html.escape(str(s))
    count = {k: sum(r.result == k for r in records) for k in (MATCH, NOTHING, UNTESTED, DECLARED)}
    p = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>",
         f"<title>Data screen: {e(info['file'])}</title><style>{STYLE}</style></head><body>",
         f"<h1>Data screen: {e(info['file'])}</h1>",
         f"<p>{len(records)} columns of numbers: <b>{count[MATCH]}</b> with a match, <b>{count[NOTHING]}</b> with nothing found, "
         f"<b>{count[UNTESTED]}</b> that could not be tested, <b>{count[DECLARED]}</b> declared by the authors.</p>",
         "<p class='note'>A match says that numbers agree with a known source. It does not say why: placeholders, plot jitter and "
         "simulations that the paper forgot to mention all match. “Nothing found” does not show that data was measured; it only "
         "means these checks, with the generators and seeds listed below, matched nothing.</p>",
         "<h2>Questions for the authors</h2>"]
    for i, q in enumerate(asked, 1):
        p.append(f"<div class='q'><p class='m'>{i}. Sheet {e(q['sheet'])}</p><p>{e(q['finding'])}</p><p>{e(q['question'])}</p>"
                 f"<p>{e(q['raw_files'])}</p></div>")
    if not asked:
        p.append("<p>None.</p>")
    p.append("<h2>Every column</h2><div class='wide'><table><tr><th>Sheet</th><th>Column</th><th>Rows</th><th>Result</th>"
             "<th>Details</th><th>Copies within the sheet</th></tr>")
    for r in records:
        p.append(f"<tr><td>{e(r.sheet)}</td><td>{e(r.column)}{': ' + e(r.label) if r.label else ''}</td><td>{e(r.rows)}</td>"
                 f"<td{' class=m' if r.result == MATCH else ''}>{e(r.result)}</td><td>{e(_result_notes(r))}</td><td>{e(r.copies)}</td></tr>")
    p.append("</table></div><h2>What was checked</h2><ul>")
    p += [f"<li>{e(s)}</li>" for s in info["checked"]]
    p.append(f"</ul><p>File SHA-256: <code>{e(info['sha256'])}</code><br>Screened {e(info['date'])}</p></body></html>")
    return "\n".join(p)


def describe(eng, most):
    S, N, L = eng.data.shape
    seeds = sorted({seed for _, seed in eng.deep.rows})
    out = [f"Generators: {_list([GENERATOR.get(n, n) for n in eng.names])}.",
           f"Seeds 0 to {N - 1}, first {L:,} numbers of each; seeds {_list([str(s) for s in seeds])}, first {eng.deep.streams.shape[1]:,}.",
           "Data scaled and shifted from a generator, on a plain or a log scale, or added to whole numbers.",
           f"Columns of at least {run_workbook.MIN_N} numbers without a gap. In long columns, up to {most} blocks of "
           f"{run_workbook.BLOCK} numbers are compared in order. Sorted or shuffled data: runs of up to {SORT_MAX:,} numbers.",
           "Not covered: other seeds and generators, data laid out across rows instead of down columns, copies between "
           "sheets or files, images, and generated data with more than half of its values changed."]
    if eng.fast:
        out.insert(0, "FAST MODE, for sorting many files: columns were compared by the rank order of 11-number stretches "
                      "and by sliding 8-number stretches. Not run: the sorted-data check and the search for columns with "
                      "several changed values. Screen any file with a match again in full before asking its authors.")
    if eng.start is not None:
        st = eng.start
        out.insert(2, f"Starting windows: seeds 0 to {st.n_counted - 1:,} and {len(st.extra)} common larger seeds, the first "
                      f"{startmatch.WIDE} numbers at strides 1 to 4; when one matches, the sheet's other columns are "
                      "searched in that seed's stream.")
    if "MATLAB.randn" not in eng.names:
        out.append("Not covered: MATLAB randn, because its script is not installed here.")
    return out


def run(path, eng, declared_path=None, want=(), most=3, say=lambda s: None):
    sheets = read_sheets(path, want)
    records = screen(sheets, eng, read_declared(declared_path, sheets), most, say)
    info = {"file": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "date": datetime.date.today().isoformat(), "checked": describe(eng, most)}
    return info, records, questions(records)


def write(out, info, records, asked):
    out = Path(out)
    out.write_text(to_html(info, records, asked), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(
        {**info, "questions": asked, "columns": [asdict(r) for r in records]}, indent=1, default=float), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Screen one spreadsheet for generator output and copied columns.")
    ap.add_argument("file"); ap.add_argument("library"); ap.add_argument("report")
    ap.add_argument("--declared"); ap.add_argument("--sheets", default=""); ap.add_argument("--max-blocks", type=int, default=3)
    ap.add_argument("--start", help="folder made by startmatch.py build: also search a million seeds' starting windows")
    ap.add_argument("--fast", action="store_true", help="fast mode for sorting many files (see the report's note)")
    a = ap.parse_args()
    if Path(a.report).suffix.lower() not in (".html", ".htm"):
        raise SystemExit("the report name must end in .html")
    want = [s.strip() for s in a.sheets.split(",") if s.strip()]
    read_declared(a.declared, read_sheets(a.file, want))          # stop on a bad input before the slow part
    names, data = seedlib.load(a.library)
    eng = Engine(names, data, matcher.DeepIndex(names), startmatch.StartIndex(a.start) if a.start else None, a.fast)
    t = time.time()
    info, records, asked = run(a.file, eng, a.declared, want, max(1, a.max_blocks), lambda s: print("  " + s, flush=True))
    write(a.report, info, records, asked)
    tally = ", ".join(f"{sum(r.result == k for r in records)} {k}" for k in (MATCH, NOTHING, UNTESTED, DECLARED))
    print(f"{info['file']}: {len(records)} columns: {tally}; {len(asked)} question(s); {time.time() - t:.0f}s; {a.report}")


if __name__ == "__main__":
    main()
