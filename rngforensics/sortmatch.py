"""Find columns that are a sorted or shuffled run of a seeded stream (dec:idea-sorted-profiles, option 2).

matcher.py compares value by value, in order, so sorting or shuffling generated data hides it. Here both the
column and each stream window are sorted first, and the sorted column must be an exact a + b*x fit of the
sorted window, every value within its own rounding. The shape of the sorted curve is never evidence by itself:
any two normal samples look alike once sorted.

Search: minimum, maximum, mean and spread of a window do not depend on order. If x = a + b*w within h, the
line through the two end points misses no value by more than 2h, so the mean and the spread must agree to 2h
too. That test is quick on running sums, cannot lose a true match, and leaves few windows to sort and fit.

Match strength is -log10 of a bound on the chance of a false match: matcher.strength's estimate for one fixed
order, times n! (a sorted fit is a fit in SOME order), times n(n-1)/2 (which two values fix a and b), times
the windows searched in both directions. Short or coarsely rounded columns cannot reach the flag threshold
however well they fit; for those testable is False and nothing is searched.

Limits: the whole run of cells must come from one run of draws, with none edited, added or removed, and
columns sorted within groups need each group on its own. Use matcher.py for data in its original order.

usage: python3 -I sortmatch.py <workbook.xlsx> <seedlib.npz> <out.json> [label] [sheets]
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this code folder only

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

import matcher

MAX_STRIDE = 4
MIN_N = 8
BATCH = 100              # stream rows handled at a time


@dataclass
class SortedMatch:
    testable: bool           # could an exact fit of this column reach the flag threshold at all?
    best_possible: float     # strength an exact fit would have
    flagged: bool = False
    strength: float = 0.0
    stream: str = ""
    seed: int = -1
    offset: int = -1
    stride: int = 0
    a: float = 0.0
    b: float = 0.0
    n: int = 0
    windows: int = 0


class Streams:
    """Library rows at strides 1-4 and long rows of the usual seeds at stride 1."""

    def __init__(self, names, data, deep=None):
        S, N, L = data.shape
        self.sets = [(data.reshape(S * N, L), [(str(names[i // N]), i % N) for i in range(S * N)],
                      range(1, MAX_STRIDE + 1))]
        if deep is not None:
            self.sets.append((deep.streams, [(str(names[si]), seed) for si, seed in deep.rows], [1]))

    def parts(self, n):
        """(rows, labels, stride, phase) for every substream long enough to hold n values."""
        for rows, labels, strides in self.sets:
            for stride in strides:
                for phase in range(stride):
                    if len(range(phase, rows.shape[1], stride)) >= n:
                        for i in range(0, rows.shape[0], BATCH):
                            yield rows[i:i + BATCH, phase::stride], labels[i:i + BATCH], stride, phase

    def windows(self, n):
        return sum(max(0, len(range(p, rows.shape[1], s)) - n + 1) * rows.shape[0]
                   for rows, _, strides in self.sets for s in strides for p in range(s))


def strength(h, spread, n, windows):
    """-log10 of the bound described at the top; windows = windows searched."""
    if n < 3 or not spread > 0:
        return 0.0
    p = np.minimum(1.0, 2 * np.asarray(h, float) / (spread * math.sqrt(2 * math.pi)))
    logp = np.sort(np.log10(np.maximum(np.broadcast_to(p, (n,)), 1e-300)))
    log10p = (float(logp[2:].sum()) + math.lgamma(n + 1) / math.log(10) + math.log10(n * (n - 1) / 2)
              + math.log10(2 * max(windows, 1)))
    return max(0.0, -log10p)


def fit_sorted(xs, hs, ws):
    """a, b if the sorted column xs is within hs of a + b*ws (b > 0), else None."""
    a, b, t = matcher.lawson_fit(xs, ws, hs)
    if t > 1 and t < 1.5 and hs.min() > 1e-9 * np.abs(xs).max():
        a, b, t = matcher.weighted_minimax(xs, ws, hs)      # exact, where its precision is enough
    return (float(a), float(b)) if t <= 1 + 1e-6 and b > 0 else None


def match_sorted(x, h, streams) -> SortedMatch:
    """x: values in any order; h: tolerance of each value (half its rounding step)."""
    x, h = np.asarray(x, float), np.asarray(h, float)
    n, order = x.size, np.argsort(x)
    xs, hs = x[order], h[order]
    windows = streams.windows(n)
    possible = strength(hs, xs.std(), n, windows)
    out = SortedMatch(possible >= matcher.FLAG_STRENGTH, possible, n=n, windows=windows)
    if not out.testable:
        return out
    span, mean, sd = xs[-1] - xs[0], xs.mean(), xs.std()
    # the end points carry hs[0] and hs[-1]; any other value its own
    tol = 2 * hs.max() + 1e-9 * span + 16 * matcher.EPS * np.abs(xs).max()
    for rows, labels, stride, phase in streams.parts(n):
        m, k = rows.shape[1], n // 2
        lo = minimum_filter1d(rows, n, axis=1)[:, k: k + m - n + 1]
        hi = maximum_filter1d(rows, n, axis=1)[:, k: k + m - n + 1]
        c1 = np.cumsum(np.pad(rows, ((0, 0), (1, 0))), axis=1)
        c2 = np.cumsum(np.pad(rows * rows, ((0, 0), (1, 0))), axis=1)
        wm = (c1[:, n:] - c1[:, :-n]) / n
        wsd = np.sqrt(np.maximum((c2[:, n:] - c2[:, :-n]) / n - wm ** 2, 0))
        b = span / (hi - lo)
        near = np.abs(b * wsd - sd) <= tol
        rise = b * (wm - lo)
        for sign, ok in ((1, near & (np.abs(xs[0] + rise - mean) <= tol)),
                         (-1, near & (np.abs(xs[-1] - rise - mean) <= tol))):
            for r, j in np.argwhere(ok):
                ws = np.sort(sign * rows[r, j: j + n])
                line = xs[0] + span * (ws - ws[0]) / (ws[-1] - ws[0])
                if np.abs(line - xs).max() > tol:
                    continue
                f = fit_sorted(xs, hs, ws)
                if f is None:
                    continue
                st = strength(hs, min(xs.std(), f[1] * ws.std()), n, windows)
                if st > out.strength:
                    out.strength, out.flagged = st, st >= matcher.FLAG_STRENGTH
                    out.stream, out.seed = labels[r]
                    out.offset, out.stride = phase + int(j) * stride, stride
                    out.a, out.b = f[0], sign * f[1]
                if out.flagged:
                    return out
    return out


def main(path, lib, out_path, label="", sheets=""):
    import openpyxl
    from openpyxl.utils import get_column_letter

    import run_workbook
    import seedlib
    names, data = seedlib.load(lib)
    deep = _deep_rows(names)
    streams = Streams(names, data, deep)
    want = [s.strip() for s in sheets.split(",") if s.strip()]
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    found, tested, untestable, t0 = [], 0, 0, time.time()
    for ws in wb.worksheets:
        if want and ws.title not in want:
            continue
        cols = {}
        for r, row in enumerate(ws.iter_rows(values_only=True), 1):
            for c, v in enumerate(row, 1):
                cols.setdefault(c, {})[r] = v
        for c, cells in cols.items():
            for start, run in run_workbook.runs([cells.get(r) for r in range(1, max(cells) + 1)]):
                for form, x, steps, orig in run_workbook.forms(run):       # the whole run: sorting mixes blocks
                    if np.unique(x).size < 5 or not np.isfinite(x).all():
                        continue
                    h = np.maximum(steps / 2, 8 * matcher.EPS * np.maximum(1.0, np.abs(orig)))
                    m = match_sorted(x, h, streams)
                    tested += m.testable; untestable += not m.testable
                    if m.flagged:
                        rec = {"sheet": ws.title, "column": get_column_letter(c),
                               "rows": f"{start + 1}-{start + len(run)}", "form": form, **asdict(m),
                               "same_output": seedlib.same_output(m.stream, m.seed)}
                        found.append(rec)
                        print(f"  {ws.title}!{rec['column']}{rec['rows']} n={m.n} {form}, sorted: {m.stream} seed {m.seed} "
                              f"offset {m.offset} stride {m.stride} b={m.b:.6g} a={m.a:.6g} strength {m.strength:.1f}"
                              + "".join(f" (same numbers: {s})" for s in rec["same_output"]), flush=True)
    json.dump({"label": label, "tested": tested, "could_not_test": untestable, "flagged": found}, open(out_path, "w"), indent=1)
    print(f"{label or path}: {tested} tested, {untestable} could not be tested, {len(found)} flagged, {time.time() - t0:.0f}s")


class _deep_rows:
    """The long streams of matcher.DeepIndex without its transforms (which take ~1 GB)."""

    def __init__(self, names):
        import seedlib
        self.rows, rows = [], []
        for si, name in enumerate(names):
            if str(name) in seedlib.STREAMS:
                for seed in matcher.DEEP_SEEDS:
                    self.rows.append((si, seed))
                    rows.append(seedlib.stream(str(name), seed, matcher.DEEP_LEN))
        self.streams = np.vstack(rows)


if __name__ == "__main__":
    main(*sys.argv[1:6])
