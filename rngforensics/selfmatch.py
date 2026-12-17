"""Self-match mode: find series in one dataset that are copies of other series in it.

Same method as matcher.py (decision: correlation screen, then exact-fit
confirm), with the other columns of the table as the reference instead of RNG
streams. Finds a stretch of column j that equals a + b * (a stretch of column i)
to within rounding:

  * exact copy      a = 0, b = 1
  * scaled / offset any other a, b (e.g. curves multiplied by a constant)
  * partial/shifted the copied stretch can start at different rows in i and j
  * within one column  a block of rows that appears twice down the same column (i = j), the two
                       stretches not overlapping; values that recur all through the column, like a
                       list of doses repeated for every group, are not counted

Steps: cut each column into short chunks; screen each chunk against every
window of every other column by Pearson r; confirm with a minimax fit whose
tolerance allows for rounding in BOTH columns; grow confirmed chunks as far as
the fit still holds; merge.

Excluded: columns with fewer than MIN_UNIQUE distinct values (constant or
saturated) and index-like columns (evenly spaced, monotonic: time, well number).

History: 2026-12-17 copies within one column (a self-join) added; pinned by test_selfmatch_selfjoin.py.
Same day: a column's rounding is the coarsest grid its values sit on, not the digits printed (averages of three
readings print as 40.3266666666667 but sit on a grid of 1/300), and a stretch's noise allows for smooth curves
(third and fourth differences), so a decay curve is not a copy of itself shifted in time. Chunks that barely
move at the rounding's scale are not screened, which keeps the check fast on smooth real series.
2026-12-16 a stretch is scored on its own movement, not only on how far apart whole columns sit
(track numbers and lists of bins were flagged as copies); pinned by test_selfmatch_stretches.py.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, asdict

import numpy as np

from matcher import minimax_fit

CHUNK = 6            # rows per screening chunk
MIN_LEN = 6          # shortest copied stretch reported
MIN_LEN_SELF = 10    # shortest repeat reported within one column: slowly drifting readings can line up over a few rows
MIN_UNIQUE = 5       # distinct values a column/stretch needs to count
SCREEN_R = 0.95
SCREEN_R_SELF = 0.99   # within one column: a pasted block correlates near 1 with its source; smooth series
                       # correlate highly with themselves at small shifts, and each candidate costs an exact fit
FLAG_STRENGTH = 6.0  # same threshold as the RNG matcher (accepted decision)


@dataclass
class Copy:
    source_col: int
    source_row: int
    copy_col: int
    copy_row: int
    length: int
    a: float
    b: float
    kind: str            # "exact", "scaled/offset"
    max_resid: float
    tolerance: float
    strength: float
    flagged: bool


def is_index_like(x: np.ndarray) -> bool:
    d = np.diff(x)
    if d.size < 2 or not (np.all(d > 0) or np.all(d < 0)):
        return False
    return float(np.std(d)) <= 0.05 * float(np.mean(np.abs(d)))


def usable_columns(table: np.ndarray, steps):
    keep = []
    for c in range(table.shape[1]):
        x = table[:, c]
        x = x[~np.isnan(x)]
        if np.unique(x).size >= MIN_UNIQUE and not is_index_like(x):
            keep.append(c)
    return keep


def _windows(x, w):
    return np.lib.stride_tricks.sliding_window_view(x, w)


def _normed_windows(x, step=0.0):
    """Each CHUNK-long window of x, centred and divided by CHUNK * its spread, so that a chunk's correlation with
    every window is one product. Rows with a gap, no spread, or no movement beyond twice the rounding are zero:
    they correlate with nothing (as for the chunks themselves: a stretch that barely moves cannot show a copy,
    and a copy that also covers livelier rows is found from those)."""
    W = _windows(x, CHUNK)
    ok = ~np.isnan(W).any(axis=1)
    if ok.any() and step > 0:
        idx = np.flatnonzero(ok)
        ok[idx[window_noise(W[idx]) <= 2 * step]] = False
    Wn = np.zeros(W.shape)
    sdw = np.zeros(W.shape[0])
    if ok.any():
        Wc = W[ok] - W[ok].mean(axis=1, keepdims=True)
        sd = W[ok].std(axis=1)
        live = sd > 0
        Wc[live] /= (CHUNK * sd[live])[:, None]
        Wc[~live] = 0.0
        Wn[ok] = Wc
        sdw[ok] = sd
    return Wn, ok, sdw


def _r(chunk, W):
    z = (chunk - chunk.mean()) / chunk.std()
    Wc = W - W.mean(axis=1, keepdims=True)
    sd = W.std(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (Wc @ z) / (chunk.size * sd)


def _cheb_line(y, x):
    """Minimax fit y ~ a + b*x for a few points: (a, b, max |residual|).

    The best worst-case line for a set of points is the best one for its hardest three points, and its error
    is the largest of the three-point errors (the points sorted by x; for three, the line is parallel to the
    outer two and halfway to the middle one). All triples are worked out at once.
    """
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    n = x.size
    i, j, k = np.array(list(itertools.combinations(range(n), 3))).T
    dx = x[k] - x[i]
    ok = dx > 0
    if not ok.any():
        return float(y.mean()), 0.0, float(np.abs(y - y.mean()).max())
    i, j, k, dx = i[ok], j[ok], k[ok], dx[ok]
    b = (y[k] - y[i]) / dx
    a = (y[i] + y[j] - b * (x[i] + x[j])) / 2
    e = np.abs(y[i] - a - b * x[i])
    t = int(np.argmax(e))
    a_, b_ = float(a[t]), float(b[t])
    worst = float(np.abs(y - a_ - b_ * x).max())
    # each three-point error is a lower bound on the best error; a line that reaches the largest is optimal.
    # With repeated x values the rule can miss, and the solver decides.
    if worst > float(e[t]) * (1 + 1e-9) + 1e-15 * max(1.0, float(np.abs(y).max())):
        return minimax_fit(y, x)
    return a_, b_, worst


def _fits(xs, ys, half_x, half_y):
    """Minimax fit ys ~ a + b*xs; holds if max residual is within rounding of both.

    Pre-check: for any a, b the max residual is at least the RMS residual of
    the least-squares fit, so a least-squares RMS above the tolerance rules the
    pair out without the slower minimax solve.
    """
    A = np.c_[np.ones(xs.size), xs]
    (a0, b0), *_ = np.linalg.lstsq(A, ys, rcond=None)
    rms = float(np.sqrt(np.mean((ys - a0 - b0 * xs) ** 2)))
    tol0 = (half_y + abs(b0) * half_x) * 1.5 + 1e-12 * max(1.0, float(np.abs(ys).max()))
    if rms > tol0:
        return a0, b0, rms, tol0, False
    a, b, t = _cheb_line(ys, xs) if xs.size <= 12 else minimax_fit(ys, xs)
    tol = half_y + abs(b) * half_x
    tol = tol * (1 + 1e-9) + 1e-12 * max(1.0, float(np.abs(ys).max()))
    return a, b, t, tol, t <= tol


def pair_noise(data: dict) -> float:
    """How far apart genuinely different series in this dataset sit.

    For each column, the RMS residual of its best least-squares fit
    (a + b*x) to any other column; the median over columns. Series that share
    a shape (wells of one group, repeated curves) sit closer than independent
    random values would, so this, not a column's overall spread, sets the
    chance of a false fit. Copies are a minority, so the median is robust to them.
    """
    cols = list(data)
    best = []
    for j in cols:
        y = data[j]; m = np.inf
        for i in cols:
            if i == j:
                continue
            x = data[i]; ok = ~(np.isnan(x) | np.isnan(y))
            if ok.sum() < MIN_LEN:
                continue
            A = np.c_[np.ones(ok.sum()), x[ok]]
            coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
            m = min(m, float(np.sqrt(np.mean((y[ok] - A @ coef) ** 2))))
        if np.isfinite(m):
            best.append(m)
    return float(np.median(best)) if best else np.inf


def stretch_noise(seg) -> float:
    """How far one value of a stretch sits from where its neighbours put it.

    The smaller of the spread about a straight line in row order and the typical second difference
    (a median, so that one jump is not evidence for a whole stretch; scaled to a single value). A stretch that counts up, stands still or drifts smoothly has next to
    none, and then another such stretch fits it for no better reason than being smooth too.
    """
    seg = np.asarray(seg, float)
    t = np.arange(seg.size) - (seg.size - 1) / 2
    line = seg - seg.mean() - t * float(t @ seg) / float(t @ t)
    # the k-th difference of independent noise has spread sqrt(C(2k, k)) times the noise; smooth curves have little
    diffs = [1.4826 * np.median(np.abs(np.diff(seg, k))) / math.sqrt(math.comb(2 * k, k))
             for k in (2, 3, 4) if seg.size > k + 2]
    return float(min([np.sqrt(np.mean(line ** 2))] + diffs))


def window_noise(W) -> np.ndarray:
    """stretch_noise of each row of W (windows of one length), all at once."""
    W = np.asarray(W, float)
    n = W.shape[1]
    t = np.arange(n) - (n - 1) / 2
    line = W - W.mean(axis=1, keepdims=True) - np.outer(W @ t / float(t @ t), t)
    out = np.sqrt(np.mean(line ** 2, axis=1))
    for k in (2, 3, 4):
        if n > k + 2:
            d = 1.4826 * np.median(np.abs(np.diff(W, k, axis=1)), axis=1) / math.sqrt(math.comb(2 * k, k))
            out = np.minimum(out, d)
    return out


def grid_step(x, step) -> float:
    """The coarsest grid all values sit on, if coarser than `step` (the step their printed digits give).

    For d = 0..6 decimals, each value's smallest denominator k <= 64 with value * 10^d * k a whole number is
    found; the grid is 10^-d / lcm(k) when every value has one and the lcm is at most 3600. Averages of
    differing numbers of readings (thirds, quarters, ninths in one column) give such grids.
    """
    v = np.asarray(x, float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return float(step)
    ks = np.arange(1, 65)
    for d in range(0, 7):
        u = v[:, None] * (10.0 ** d) * ks[None, :]
        # a nonzero value sits on a grid only as a nonzero multiple of it: 3e-10 is not "0 to the nearest 1"
        on = (np.abs(u - np.round(u)) <= 1e-7 * np.maximum(1.0, np.abs(u))) & ((np.round(u) != 0) | (v[:, None] == 0))
        if not on.any(axis=1).all():
            continue
        first = ks[np.argmax(on, axis=1)]
        lcm = 1
        for k in np.unique(first):
            lcm = math.lcm(lcm, int(k))
            if lcm > 3600:
                break
        if lcm <= 3600:
            q = 10.0 ** -d / lcm
            return max(float(step), q)
    return float(step)


def lattice_step(x, step) -> float:
    """The instrument's own step, when every value sits on one lattice u0 + m*q coarser than the printed digits.

    A balance that resolves 1/96 of a percent, printed to 4 decimals, gives a slowly falling reading as a
    staircase; two such staircases line up for no better reason than their stairs, and against the printed
    step they look like a precise copy. Found 2026-12-17 on thermogravimetry curves in a Nature Communications
    source-data file. q is fitted over all values (the printed gaps are rounded); every value must sit within
    the printed rounding of the lattice, else the printed step stands.
    """
    v = np.asarray(x, float)
    u = np.unique(v[np.isfinite(v)])
    if u.size < 5:
        return float(step)
    d = np.diff(u)
    q = float(d.min())
    if q <= 1.5 * step:
        return float(step)
    off = u - u[0]
    # refine q over ever wider ranges (tenfold each time), so that rounding in the printed gaps cannot add up to
    # a whole step down the lattice before q is known well enough for that range
    reach = 20.0
    while True:
        near = off <= reach * q
        m = np.round(off[near] / q)
        if (m > 0).any():
            q = float(m @ off[near] / (m @ m))
        if near.all():
            break
        reach *= 10
    m = np.round(off / q)
    # a few values sit near some lattice a few steps wide by chance (each within +-step of it with probability
    # about 2*step/q): count a lattice only when chance would explain it less than once in a million
    if (u.size - 2) * math.log10(min(1.0, 2 * step / q)) > -6:
        return float(step)
    if np.abs(off - m * q).max() <= step * (1 + 1e-6) + 1e-12 * max(1.0, float(np.abs(u).max())):
        return max(float(step), q)
    return float(step)


def _value_counts(x):
    v, n = np.unique(x[~np.isnan(x)], return_counts=True)
    return dict(zip(v.tolist(), n.tolist()))


def _recurring(seg, counts) -> bool:
    """True when the stretch's values recur all through the column (a design list such as doses or times
    repeated per group), not just in the two copies: most of its values appear three or more times."""
    return float(np.median([counts.get(float(v), 1) for v in seg])) >= 3


def strength(n, tol, noise, comparisons, exact_copy):
    """-log10 approximate chance-match probability for a stretch of n values.

    Each value of an independent-but-similar series lands within +-tol of the
    fit with probability about 2*tol / (noise * sqrt(2*pi)), where noise is
    pair_noise() of the dataset or stretch_noise() of the stretch, whichever is less. A scaled/offset copy uses two values to fit
    a and b; an exact copy uses none. When noise is no bigger than the
    rounding, copies cannot be told from similar series and strength is 0.
    """
    p1 = min(1.0, 2 * tol / (noise * math.sqrt(2 * math.pi))) if noise > 0 else 1.0
    if p1 >= 1.0:
        return 0.0
    free = 0 if exact_copy else 2
    log10p = (n - free) * math.log10(p1) + math.log10(max(comparisons, 1))
    return max(0.0, -log10p)


def find_copies(table: np.ndarray, steps) -> list[Copy]:
    """table: rows x columns (NaN = empty). steps: rounding step per column."""
    table = np.asarray(table, float)
    steps = np.array([max(grid_step(table[:, c], st), lattice_step(table[:, c], st))
                      for c, st in enumerate(np.asarray(steps, float))])
    cols = usable_columns(table, steps)
    data = {c: table[:, c] for c in cols}
    n_rows = table.shape[0]
    comparisons = max(1, len(cols) * len(cols) * n_rows * n_rows // CHUNK)
    counts = {c: _value_counts(data[c]) for c in cols}
    noise = pair_noise(data)
    found: dict[tuple, Copy] = {}
    normed = {c: _normed_windows(data[c], steps[c]) for c in cols}
    # stretches already grown, by search direction, column pair and offset: their rows. Both directions are
    # still searched, because a scaled copy's strength depends on which column is taken as the source
    covered: dict[tuple, list] = {}

    def _span(i, si, j, sj, L):
        return (i, j, sj - si), sj, sj + L

    for j in cols:
        y = data[j]
        starts = np.arange(0, n_rows - CHUNK + 1, CHUNK)
        chunks = y[starts[:, None] + np.arange(CHUNK)] if starts.size else np.zeros((0, CHUNK))
        whole = ~np.isnan(chunks).any(axis=1)
        moving = np.zeros(starts.size, bool)
        if whole.any():
            moving[whole] = window_noise(chunks[whole]) > 2 * steps[j]
        for start, live in zip(starts.tolist(), moving):
            ch = y[start:start + CHUNK]
            # a chunk that barely moves at the rounding's scale cannot show a copy (its strength would be near 0);
            # a copy that also covers livelier rows is found from those
            if not live or np.unique(ch).size < 3:
                continue
            for i in cols:
                x = data[i]
                Wn, ok, sdw = normed[i]
                if not ok.any():
                    continue
                sdy = ch.std()
                r = Wn @ ((ch - ch.mean()) / sdy)
                if i == j:          # the same column: only windows wholly after this chunk (each pair once)
                    r[:start + CHUNK] = 0.0
                cand = np.flatnonzero(np.abs(r) >= (SCREEN_R_SELF if i == j else SCREEN_R))
                if cand.size:
                    # _fits' least-squares pre-check for every candidate at once: the line's RMS residual is
                    # sd_y*sqrt(1-r^2) and its slope r*sd_y/sd_x; only windows that pass it (with a margin for
                    # rounding in the arithmetic) go on to _fits, which decides
                    rc = r[cand]
                    rms = sdy * np.sqrt(np.maximum(0.0, 1 - rc * rc))
                    b0 = rc * sdy / sdw[cand]
                    tol0 = (steps[j] / 2 + np.abs(b0) * steps[i] / 2) * 1.5 + 1e-12 * max(1.0, float(np.abs(ch).max()))
                    cand = cand[rms <= tol0 * (1 + 1e-6) + 1e-12 * sdy]
                for k in cand:
                    key0, lo, hi_row = _span(i, int(k), j, start, CHUNK)
                    if any(a0 <= lo and hi_row <= b0 for a0, b0 in covered.get(key0, ())):
                        continue    # inside a stretch already grown, at the same offset: it would grow the same
                    hi, hj = steps[i] / 2, steps[j] / 2
                    a, b, t, tol, good = _fits(x[k:k + CHUNK], ch, hi, hj)
                    if not good:
                        continue
                    # grow the stretch backwards and forwards while the fit holds
                    si, sj, L = k, start, CHUNK
                    gap = abs(sj - si) if i == j else n_rows      # within one column the two stretches may not overlap
                    grown = False
                    while si > 0 and sj > 0 and L < gap and not np.isnan(x[si - 1]) and not np.isnan(y[sj - 1]):
                        # the current line already fitting the next row is enough to know a fit exists
                        if abs(y[sj - 1] - a - b * x[si - 1]) <= tol:
                            si, sj, L, grown = si - 1, sj - 1, L + 1, True
                            continue
                        a2, b2, t2, tol2, g = _fits(x[si - 1:si + L], y[sj - 1:sj + L], hi, hj)
                        if not g:
                            break
                        si, sj, L, a, b, t, tol = si - 1, sj - 1, L + 1, a2, b2, t2, tol2
                    while si + L < n_rows and sj + L < n_rows and L < gap and not np.isnan(x[si + L]) and not np.isnan(y[sj + L]):
                        if abs(y[sj + L] - a - b * x[si + L]) <= tol:
                            L, grown = L + 1, True
                            continue
                        a2, b2, t2, tol2, g = _fits(x[si:si + L + 1], y[sj:sj + L + 1], hi, hj)
                        if not g:
                            break
                        L, a, b, t, tol = L + 1, a2, b2, t2, tol2
                    key0, lo, hi_row = _span(i, si, j, sj, L)
                    covered.setdefault(key0, []).append((lo, hi_row))
                    if grown:       # the reported line and tolerance: one best fit over the whole stretch
                        a2, b2, t2, tol2, g = _fits(x[si:si + L], y[sj:sj + L], hi, hj)
                        if g:
                            a, b, t, tol = a2, b2, t2, tol2
                    seg = y[sj:sj + L]
                    if L < (MIN_LEN_SELF if i == j else MIN_LEN) or min(np.unique(seg).size, np.unique(x[si:si + L]).size) < MIN_UNIQUE:
                        continue
                    exact = float(np.abs(seg - x[si:si + L]).max()) <= (hi + hj) * (1 + 1e-9) + 1e-12
                    if i == j and _recurring(seg, counts[j]):
                        continue
                    if exact:
                        a, b, t, tol = 0.0, 1.0, float(np.abs(seg - x[si:si + L]).max()), hi + hj
                    # only movement the stretch itself shows is evidence, on both sides of the fit
                    # strength grows with the noise, so with the table's noise as the most it could be: if that
                    # gives 0, the stretch's own noise (slower to work out) gives 0 too
                    st = strength(L, tol, noise, comparisons, exact) if math.isfinite(noise) else 1.0
                    if st > 0:
                        local = min(noise, stretch_noise(seg), abs(b) * stretch_noise(x[si:si + L]))
                        st = strength(L, tol, local, comparisons, exact)
                    # report each pair once, lower column number first
                    if i < j or (i == j and si < sj):
                        c = Copy(int(i), int(si), int(j), int(sj), int(L), float(a), float(b),
                                 "exact" if exact else "scaled/offset", float(t), float(tol),
                                 float(st), bool(st >= FLAG_STRENGTH))
                    else:
                        c = Copy(int(j), int(sj), int(i), int(si), int(L), float(-a / b), float(1 / b),
                                 "exact" if exact else "scaled/offset", float(t), float(tol),
                                 float(st), bool(st >= FLAG_STRENGTH))
                    key = (c.source_col, c.copy_col, c.copy_row - c.source_row)
                    if key not in found or (found[key].length, found[key].strength) < (c.length, c.strength):
                        found[key] = c
    return sorted(found.values(), key=lambda c: (-c.strength, c.source_col, c.copy_col))


def as_rows(copies):
    return [asdict(c) for c in copies]
