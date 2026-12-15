"""Two-stage matcher (design decision: correlation screen, then exact-fit confirm).

Stage 1 - screen: Pearson r of a published column against every window of
every cached stream, at strides 1..MAX_STRIDE (a column of a 2-D array is a
strided slice of the stream). Scale and shift do not change r, so data made
as a + b*randn(n) gives r ~ 1, limited only by rounding.

Stage 2 - confirm: a minimax (Chebyshev) fit x ~ a + b*w; the match holds only
if every residual is within half the rounding step. Least squares is not
used here because it can exceed that bound even for a true match.

Match strength is -log10 of an approximate false-match probability, with the
number of windows searched counted in (look-elsewhere). It is an estimate,
and the planted-seed test measures the real false-match rate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import linprog
from scipy.signal import fftconvolve

MAX_STRIDE = 4
SCREEN_R = 0.95          # stage-1 candidate threshold
TOP_K = 20               # at most this many candidates go to stage 2
FLAG_STRENGTH = 6.0      # -log10 p at or above which a confirmed fit is flagged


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


def infer_step(values_as_text) -> float:
    """Rounding step from how many decimals the published values carry."""
    d = 0
    for s in values_as_text:
        s = str(s).strip().lower()
        if "e" in s:
            mant, exp = s.split("e")
            dec = len(mant.split(".")[1]) if "." in mant else 0
            d = max(d, dec - int(exp))
        elif "." in s:
            d = max(d, len(s.split(".")[1]))
    return 10.0 ** (-d)


def _windows_r(sub: np.ndarray, z: np.ndarray) -> np.ndarray:
    """r of z (standardized, length n) against every length-n window of each row of sub."""
    n = z.size
    dot = fftconvolve(sub, z[::-1][None, :], mode="valid", axes=1)
    c1 = np.cumsum(np.pad(sub, ((0, 0), (1, 0))), axis=1)
    c2 = np.cumsum(np.pad(sub * sub, ((0, 0), (1, 0))), axis=1)
    s1 = c1[:, n:] - c1[:, :-n]
    s2 = c2[:, n:] - c2[:, :-n]
    var = np.maximum(s2 / n - (s1 / n) ** 2, 1e-300)
    return dot / (n * np.sqrt(var))


MAX_N = 200  # longest column the precomputed index handles


class Index:
    """Precomputed FFTs and running sums of every strided substream (built once)."""

    def __init__(self, data, max_stride=MAX_STRIDE, max_n=MAX_N):
        S, N, L = data.shape
        self.N = N
        flat = data.reshape(S * N, L)
        self.parts = []
        for stride in range(1, max_stride + 1):
            for phase in range(stride):
                sub = flat[:, phase::stride]
                m = sub.shape[1]
                nfft = 1 << int(math.ceil(math.log2(m + max_n)))
                F = np.fft.rfft(sub.astype(np.float32), nfft, axis=1).astype(np.complex64)
                c1 = np.cumsum(np.pad(sub, ((0, 0), (1, 0))), axis=1)
                c2 = np.cumsum(np.pad(sub * sub, ((0, 0), (1, 0))), axis=1)
                self.parts.append((stride, phase, m, nfft, F, c1, c2))


def screen(x: np.ndarray, index: Index):
    """Stage 1. Returns candidate (|r|, stream_idx, seed, offset, stride) and windows searched."""
    x = np.asarray(x, float)
    n = x.size
    z = ((x - x.mean()) / x.std()).astype(np.float32)
    N = index.N
    cands, searched = [], 0
    for stride, phase, m, nfft, F, c1, c2 in index.parts:
        if m < n:
            continue
        Z = np.fft.rfft(z[::-1], nfft)
        full = np.fft.irfft(F * Z[None, :], nfft, axis=1)
        dot = full[:, n - 1: m]                      # 'valid' part
        s1 = c1[:, n:] - c1[:, :-n]
        s2 = c2[:, n:] - c2[:, :-n]
        var = np.maximum(s2 / n - (s1 / n) ** 2, 1e-300)
        r = dot / (n * np.sqrt(var))
        searched += r.size
        hit = np.argwhere(np.abs(r) >= SCREEN_R)
        for row, j in hit:
            cands.append((float(abs(r[row, j])), row // N, row % N, phase + j * stride, stride))
    cands.sort(reverse=True)
    return cands[:TOP_K], searched


def minimax_fit(x, w):
    """Chebyshev fit x ~ a + b*w: minimise max |x - a - b w|."""
    n = x.size
    # variables a, b, t ; minimise t
    A = np.vstack([np.c_[-np.ones(n), -w, -np.ones(n)],
                   np.c_[np.ones(n), w, -np.ones(n)]])
    rhs = np.r_[-x, x]
    res = linprog([0, 0, 1], A_ub=A, b_ub=rhs, bounds=[(None, None)] * 3, method="highs")
    a, b, t = res.x
    return a, b, t


def strength(n, step, x_sd, windows_searched):
    """-log10 of an approximate false-match probability.

    Two values fix a and b; each further value must land within one rounding
    step of the prediction. For data with spread x_sd that happens with
    probability about step / (x_sd * sqrt(2*pi)) per value. Multiplied by the
    number of windows searched.
    """
    p1 = min(1.0, step / (x_sd * math.sqrt(2 * math.pi)))
    if p1 >= 1.0:
        return 0.0
    log10p = (n - 2) * math.log10(p1) + math.log10(max(windows_searched, 1))
    return max(0.0, -log10p)


def match(x, step, names, data, index: Index):
    """Best match for one published column, or None if stage 1 finds nothing."""
    x = np.asarray(x, float)
    n = x.size
    cands, searched = screen(x, index)
    half = step / 2
    tol = half * (1 + 1e-9) + 1e-12 * max(1.0, np.abs(x).max())
    best = None
    for r, si, seed, off, stride in cands:
        w = data[si, seed, off: off + stride * (n - 1) + 1: stride]
        a, b, t = minimax_fit(x, w)
        exact = t <= tol
        st = strength(n, step, x.std(), searched) if exact else 0.0
        m = Match(names[si], int(seed), int(off), int(stride), float(r), float(a), float(b),
                  float(t), float(half), bool(exact), float(st), bool(exact and st >= FLAG_STRENGTH))
        if best is None or (m.exact_fit, m.strength, m.r) > (best.exact_fit, best.strength, best.r):
            best = m
        if m.flagged:
            break
    return best


def as_row(m: Match | None) -> dict:
    return asdict(m) if m else {}
