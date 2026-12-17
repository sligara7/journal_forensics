"""Two-stage matcher (design decision: correlation screen, then exact-fit confirm).

Stage 1 - screen: Pearson r of a published column against every window of
every cached stream, at strides 1..MAX_STRIDE (a column of a 2-D array is a
strided slice of the stream). Scale and shift do not change r, so data made
as a + b*randn(n) gives r ~ 1, limited only by rounding.
  * deep: the same screen over long streams (DEEP_LEN draws) for the seeds people
    rarely change (DEEP_SEEDS), at stride 1
  * chunked: if the whole column finds nothing, short chunks of it are screened
    too, so one edited value cannot hide the match

Stage 2 - confirm: fit x ~ a + b*w and require values to sit within half of
their OWN rounding step (each value's decimals, never below a floating-point
floor). k-of-n: a and b come from pairs of values; the largest set that fits
is kept, refined by a weighted minimax (Chebyshev) fit. A match needs at least
MIN_K values and at least MIN_SHARE of the column.

Match strength is -log10 of an approximate false-match probability: each
fitting value lands within its tolerance by chance with probability about
2h / (sd * sqrt(2*pi)); two values fix a and b; when not every value fits, the
choice of which k fit and the pairs tried are counted in; so is every window
searched (look-elsewhere). The planted tests measure the real false-match rate.

History: 2026-12-15 per-value tolerance, deep search, chunked screen and k-of-n
added after fact:matcher-misses-matlab-cases-2026-12-15; pinned by
test_matcher_fixes.py. Same day: strength uses the spread the stream explains, and the
two most precise values pay for a and b; pinned by test_matcher_calibration.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import linprog

MAX_STRIDE = 4
SCREEN_R = 0.95          # stage-1 candidate threshold, whole column
CHUNK_R = 0.995          # stage-1 threshold for short chunks
CHUNK = 8                # values per chunk
CHUNK_POS = 4            # chunks screened per column
TOP_K = 20               # at most this many candidates go to stage 2 per screen
FLAG_STRENGTH = 6.0      # -log10 p at or above which a confirmed fit is flagged
MIN_K = 8                # fewest values that must fit
MIN_SHARE = 0.5          # least share of the column that must fit
DEEP_SEEDS = (0, 1, 42, 123, 1234, 12345)
DEEP_LEN = 200_000
MAX_N = 200              # longest column the precomputed index handles
DIRECT_MAX = 32         # templates this short are slid as plain dot products, not through an FFT
PAIR_POINTS = 30         # values used to propose (a, b) pairs in the k-of-n fit
EPS = np.finfo(float).eps


@dataclass
class Match:
    stream: str
    seed: int
    offset: int
    stride: int
    r: float
    a: float
    b: float
    max_resid: float
    half_step: float
    exact_fit: bool
    strength: float          # -log10(false-match probability), approx.
    flagged: bool
    k: int = 0               # values that fit
    n: int = 0               # values tested
    source: str = "library"  # "library" (seeds 0-999) or "deep" (long default-seed streams)


def _decimals(s: str) -> int:
    s = str(s).strip().lower()
    if "e" in s:
        mant, exp = s.split("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return max(0, dec - int(exp))
    return len(s.split(".")[1]) if "." in s else 0


def infer_steps(values_as_text) -> np.ndarray:
    """Rounding step of each value, from the decimals that value carries."""
    return np.array([10.0 ** -_decimals(s) for s in values_as_text])


def infer_step(values_as_text) -> float:
    """One rounding step for a column (the finest any value carries)."""
    return float(infer_steps(list(values_as_text)).min())


class _StreamParts:
    """Precomputed FFTs and running sums of strided substreams of a set of rows."""

    def __init__(self, flat, strides, max_n=MAX_N):
        self.parts = []
        for stride in strides:
            for phase in range(stride):
                sub = flat[:, phase::stride]
                m = sub.shape[1]
                nfft = 1 << int(math.ceil(math.log2(m + max_n)))
                F = np.fft.rfft(sub.astype(np.float32), nfft, axis=1).astype(np.complex64)
                c1 = np.cumsum(np.pad(sub, ((0, 0), (1, 0))), axis=1)
                c2 = np.cumsum(np.pad(sub * sub, ((0, 0), (1, 0))), axis=1)
                self.parts.append((stride, phase, m, nfft, F, c1, c2, sub))


class Index(_StreamParts):
    """Library seeds 0..N-1, every stride 1..MAX_STRIDE (built once)."""
    source = "library"

    def __init__(self, data, max_stride=MAX_STRIDE, max_n=MAX_N):
        S, N, L = data.shape
        self.N, self.data = N, data
        super().__init__(data.reshape(S * N, L), range(1, max_stride + 1), max_n)

    def meta(self, row):
        return row // self.N, row % self.N

    def window(self, si, seed, off, stride, n):
        w = self.data[si, seed, off: off + stride * (n - 1) + 1: stride]
        return w if w.size == n else None


class DeepIndex(_StreamParts):
    """Long streams for DEEP_SEEDS, stride 1, for every stream the library has."""
    source = "deep"

    def __init__(self, names=None, seeds=DEEP_SEEDS, length=DEEP_LEN, max_n=MAX_N):
        import seedlib
        names = list(names) if names is not None else list(seedlib.STREAMS)
        self.rows, arrs = [], []
        for si, name in enumerate(names):
            if name not in seedlib.STREAMS:
                continue
            for seed in seeds:
                self.rows.append((si, seed))
                arrs.append(seedlib.stream(name, seed, length))
        self.streams = np.vstack(arrs)
        super().__init__(self.streams, [1], max_n)

    def meta(self, row):
        return self.rows[row]

    def window(self, si, seed, off, stride, n):
        row = self.rows.index((si, seed))
        w = self.streams[row, off: off + stride * (n - 1) + 1: stride]
        return w if w.size == n else None


def screen(x, index, threshold=SCREEN_R, strides=None):
    """Candidates (|r|, stream_idx, seed, offset, stride) for x, and windows searched."""
    x = np.asarray(x, float)
    n = x.size
    sd = x.std()
    if sd == 0:
        return [], 0
    z = ((x - x.mean()) / sd).astype(np.float32)
    cands, searched = [], 0
    for stride, phase, m, nfft, F, c1, c2, sub in index.parts:
        if m < n or (strides and stride not in strides):
            continue
        if n <= DIRECT_MAX:
            # a short template: n multiply-adds per window beat a full-length FFT of every stream
            dot = np.zeros((sub.shape[0], m - n + 1))
            for k in range(n):
                dot += float(z[k]) * sub[:, k: k + m - n + 1]
        else:
            Z = np.fft.rfft(z[::-1], nfft)
            full = np.fft.irfft(F * Z[None, :], nfft, axis=1)
            dot = full[:, n - 1: m]
        s1 = c1[:, n:] - c1[:, :-n]
        s2 = c2[:, n:] - c2[:, :-n]
        var = np.maximum(s2 / n - (s1 / n) ** 2, 1e-300)
        r = dot / (n * np.sqrt(var))
        searched += r.size
        hit = np.argwhere(np.abs(r) >= threshold)
        if hit.size > 4 * TOP_K:   # keep the strongest only
            rv = np.abs(r[hit[:, 0], hit[:, 1]])
            hit = hit[np.argsort(-rv)[:4 * TOP_K]]
        for row, j in hit:
            si, seed = index.meta(int(row))
            cands.append((float(abs(r[row, j])), si, seed, phase + int(j) * stride, stride))
    cands.sort(reverse=True)
    return cands[:TOP_K], searched


_INV_CACHE = {}


def _inv_spread(index, k, part, clen):
    """1 / (clen * spread) of every window of one part; kept for the standard chunk length (fast mode)."""
    key = (id(index), k, clen)
    if key in _INV_CACHE:
        return _INV_CACHE[key]
    stride, phase, m, nfft, F, c1, c2, sub = part
    s1 = c1[:, clen:] - c1[:, :-clen]
    s2 = c2[:, clen:] - c2[:, :-clen]
    inv = (1.0 / (clen * np.sqrt(np.maximum(s2 / clen - (s1 / clen) ** 2, 1e-300)))).astype(np.float32)
    if clen == CHUNK:
        _INV_CACHE[key] = inv
    return inv


def screen_chunks(x, positions, clen, index, threshold, strides=(1,)):
    """Candidates for several chunks of one column at once, and windows searched.

    The same as screen() on each chunk, but the windows' spread, which depends only on the chunk length, is
    worked out once for all of them. Candidates are shifted back to where the column would start: a chunk at
    `pos` of a column at stride s sits pos values further along that stride's substream.
    """
    zs = []
    for pos in positions:
        c = np.asarray(x[pos:pos + clen], float)
        sd = c.std()
        zs.append(None if sd == 0 else (c - c.mean()) / sd)
    cands, searched = [], 0
    for kpart, part in enumerate(index.parts):
        stride, phase, m, nfft, F, c1, c2, sub = part
        if (strides is not None and stride not in strides) or m < clen:
            continue
        M = m - clen + 1
        inv = _inv_spread(index, kpart, part, clen)
        live = [(pos, z) for pos, z in zip(positions, zs) if z is not None]
        if not live:
            continue
        Zc = np.array([z for _, z in live], np.float32).T              # (clen, chunks)
        rows = sub.shape[0]
        block = max(1, int(4e6 // (M * clen)))                        # about 16 MB of windows at a time
        for r0 in range(0, rows, block):
            W = np.lib.stride_tricks.sliding_window_view(sub[r0:r0 + block].astype(np.float32), clen, axis=1)
            R = (W.reshape(-1, clen) @ Zc).reshape(W.shape[0], M, len(live)) * inv[r0:r0 + block, :, None]
            searched += R.shape[0] * M * len(live)
            hit = np.argwhere(np.abs(R) >= threshold)
            if len(hit) > 4 * TOP_K:
                rv = np.abs(R[hit[:, 0], hit[:, 1], hit[:, 2]])
                hit = hit[np.argsort(-rv)[:4 * TOP_K]]
            for row, j, c in hit:
                pos = live[c][0]
                if int(j) - pos < 0:
                    continue
                si, seed = index.meta(r0 + int(row))
                cands.append((float(abs(R[row, j, c])), si, seed, phase + (int(j) - pos) * stride, stride))
    cands = sorted(set(cands), reverse=True)
    return cands[:TOP_K], searched


def weighted_minimax(x, w, h):
    """Minimise t subject to |x_i - a - b w_i| <= t h_i. Fits within tolerance iff t <= 1."""
    n = x.size
    A = np.vstack([np.c_[-np.ones(n), -w, -h], np.c_[np.ones(n), w, -h]])
    rhs = np.r_[-x, x]
    res = linprog([0, 0, 1], A_ub=A, b_ub=rhs, bounds=[(None, None)] * 3, method="highs")
    if res.x is None:
        return 0.0, 0.0, np.inf
    return tuple(res.x)


def lawson_fit(x, w, h, iters=40):
    """Weighted minimax fit of x ~ a + b*w: minimise max |r_i| / h_i.

    Lawson's iteratively reweighted least squares, on centred data, so it keeps
    full double precision (a linear-programming solver cannot resolve the
    1e-13-scale tolerances that finely rounded data needs). Returns a, b, t
    where t = max |r_i| / h_i of the best iterate; the fit holds iff t <= 1.
    """
    x0, w0 = x.mean(), w.mean()
    xc, wc = x - x0, w - w0
    u = np.ones(x.size)
    best = (0.0, 0.0, np.inf)
    for _ in range(iters):
        sw = np.sqrt(u) / h
        A = np.c_[sw, sw * wc]
        coef, *_ = np.linalg.lstsq(A, sw * xc, rcond=None)
        c, b = coef
        e = np.abs(xc - c - b * wc) / h
        t = float(e.max())
        if t < best[2]:
            best = (float(x0 + c - b * w0), float(b), t)
        u = u * e
        su = u.sum()
        if su == 0 or not np.isfinite(su):
            break
        u /= su
    return best


def minimax_fit(x, w):
    """Chebyshev fit x ~ a + b*w with one tolerance: minimise max |x - a - b w|."""
    a, b, t = weighted_minimax(np.asarray(x, float), np.asarray(w, float), np.ones(len(x)))
    return a, b, t


def robust_fit(x, w, h):
    """Largest set of values with |x_i - a - b w_i| <= h_i for one (a, b).

    Proposes (a, b) from pairs of values (spread over PAIR_POINTS of them),
    keeps the proposal most values agree with, then refines it by weighted
    minimax over that set. Returns a, b, inlier mask, pairs tried.
    """
    n = x.size
    pts = np.unique(np.linspace(0, n - 1, min(n, PAIR_POINTS)).round().astype(int))
    i, j = np.triu_indices(pts.size, 1)
    i, j = pts[i], pts[j]
    dw = w[j] - w[i]
    # equal values propose b = 0, a flat line that could crowd out a real fit
    ok = (np.abs(dw) > 1e-12 * max(1.0, float(np.abs(w).max()))) & (x[i] != x[j])
    i, j, dw = i[ok], j[ok], dw[ok]
    if i.size == 0:
        return 0.0, 0.0, np.zeros(n, bool), 0
    b = (x[j] - x[i]) / dw
    a = x[i] - b * w[i]
    res = np.abs(x[None, :] - a[:, None] - b[:, None] * w[None, :])
    cnt = (res <= 4 * h[None, :]).sum(1)
    best = int(np.argmax(cnt))
    inl = res[best] <= 4 * h
    a_, b_ = a[best], b[best]
    for _ in range(4):
        if inl.sum() < 3:
            break
        a_, b_, t = lawson_fit(x[inl], w[inl], h[inl])
        new = np.abs(x - a_ - b_ * w) <= h * (1 + 1e-9)
        if new.sum() < 3 or (new == inl).all():
            inl = new
            break
        inl = new
    return float(a_), float(b_), inl, int(i.size)


def _log10_comb(n, k):
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(10)


def strength(n, step, x_sd, windows_searched, k=None, pairs=0, h=None):
    """-log10 of an approximate false-match probability.

    Two values fix a and b; each further value must land within its tolerance
    (h, half its rounding step) of the prediction; for data with spread x_sd that
    happens with probability about 2h / (x_sd * sqrt(2*pi)) per value. When only
    k of n values fit, the choice of which k and the pairs tried are counted in.
    Multiplied by the number of windows searched.
    """
    k = n if k is None else k
    if h is None:
        h = np.full(max(k, 1), step / 2)
    p = np.minimum(1.0, 2 * np.asarray(h, float) / (x_sd * math.sqrt(2 * math.pi)))
    if (p >= 1).all() or k < 3:
        return 0.0
    logp = np.sort(np.log10(np.maximum(np.broadcast_to(p, (k,)), 1e-300)))
    # a and b are paid for by the two most precise values, not two average ones
    log10p = float(logp[2:].sum()) + math.log10(max(windows_searched, 1))
    if k < n:
        log10p += _log10_comb(n, k) + math.log10(max(pairs, 1))
    return max(0.0, -log10p)


def _evaluate(x, h, cands, index, names, searched, best):
    n = x.size
    for r, si, seed, off, stride in cands:
        w = index.window(si, seed, off, stride, n)
        if w is None:
            continue
        a, b, inl, pairs = robust_fit(x, w, h)
        k = int(inl.sum())
        if k < 3:
            continue
        resid = np.abs(x - a - b * w)
        exact = k == n
        enough = k >= MIN_K and k >= math.ceil(MIN_SHARE * n)
        # only the spread the stream explains: repeats and outliers are not evidence for it
        spread = min(float(x.std()), abs(b) * float(w[inl].std()))
        enough = enough and spread > 0
        st = strength(n, None, spread, searched, k=k, pairs=pairs, h=h[inl]) if enough else 0.0
        m = Match(names[si], int(seed), int(off), int(stride), float(r), float(a), float(b),
                  float(resid[inl].max()), float(h[inl].max()), bool(exact), float(st),
                  bool(enough and st >= FLAG_STRENGTH), k, n, index.source)
        if best is None or (m.flagged, m.strength, m.k, m.r) > (best.flagged, best.strength, best.k, best.r):
            best = m
        if m.flagged and exact:
            break
    return best


def match(x, step, names, data, index: Index, deep: DeepIndex | None = None, orig=None, chunks=True):
    """Best match for one published column, or None.

    chunks=False leaves out the chunked search, which finds columns with a few edited values (fast mode).

    step: one rounding step, or one per value (infer_steps). orig: the values as
    published when x is derived from them (fractional part, log), for the
    floating-point floor on each tolerance.
    """
    x = np.asarray(x, float)
    n = x.size
    steps = np.broadcast_to(np.asarray(step, float), (n,)).astype(float)
    mag = np.abs(np.asarray(orig, float)) if orig is not None else np.abs(x)
    h = np.maximum(steps / 2, 8 * EPS * np.maximum(1.0, mag))

    best, searched = None, 0
    sources = [index] + ([deep] if deep is not None else [])
    for src in sources:
        cands, s = screen(x, src)
        searched += s
        best = _evaluate(x, h, cands, src, names, searched, best)
        if best and best.flagged and best.exact_fit:
            return best
    if best and best.flagged:
        return best
    # chunked screen: one edited value cannot hide the match
    clen = min(CHUNK, n // 2)          # short columns get shorter chunks (at least 6 values)
    if clen >= 6 and chunks:
        positions = np.unique(np.linspace(0, n - clen, CHUNK_POS).round().astype(int))
        for src in sources:
            chunk_cands, s = screen_chunks(x, positions, clen, src, CHUNK_R)
            searched += s
            best = _evaluate(x, h, chunk_cands, src, names, searched, best)
            if best and best.flagged:
                return best
    return best


FAST_POS = 3          # chunks per column in fast mode: the start, the middle and the end


def match_fast(x, step, names, index: Index, deep: DeepIndex | None = None, orig=None, ordinals=None):
    """Fast mode: only short chunks are slid along the streams (every stride), then the exact fit.

    ordinals: {"library": OrdinalIndex, "deep": OrdinalIndex} (ordinal.py). With them, a column with a chunk
    whose rank order rounding cannot change is looked up instead of slid; others are still slid.

    An exact match makes every chunk correlate near 1, so three 8-value chunks find what the whole-column
    search finds, unless rounding is coarse enough to pull a chunk's r below CHUNK_R; one edited value spoils
    at most one chunk. The chance figure counts every window searched.
    """
    x = np.asarray(x, float)
    n = x.size
    steps = np.broadcast_to(np.asarray(step, float), (n,)).astype(float)
    mag = np.abs(np.asarray(orig, float)) if orig is not None else np.abs(x)
    h = np.maximum(steps / 2, 8 * EPS * np.maximum(1.0, mag))
    clen = min(CHUNK, n // 2)
    if clen < 6:
        return None
    positions = np.unique(np.linspace(0, n - clen, FAST_POS).round().astype(int))
    best, searched = None, 0
    for src in [index] + ([deep] if deep is not None else []):
        oi = (ordinals or {}).get(src.source)
        cands, usable = ([], 0)
        if oi is not None:
            import ordinal
            cands, usable = ordinal.candidates(x, h, oi)
        if usable:
            searched += oi.windows
        else:
            cands, s = screen_chunks(x, positions, clen, src, CHUNK_R, strides=None)
            searched += s
        best = _evaluate(x, h, cands, src, names, searched, best)
        if best and best.flagged:
            return best
    return best


def as_row(m: Match | None) -> dict:
    return asdict(m) if m else {}
