"""Seed library: raw output of common generators for seeds 0..N-1.

Each stream is the sequence of values a fresh generator produces after
seeding, with no transform applied. Published data made as
``a + b * stream[offset::stride][:n]`` is an affine image of a window of one
of these streams, which is what the matcher looks for.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

N_SEEDS = 1000
STREAM_LEN = 2000


def _np_legacy_normal(seed, L):
    return np.random.RandomState(seed).randn(L)


def _np_legacy_uniform(seed, L):
    return np.random.RandomState(seed).rand(L)


def _np_gen_normal(seed, L):
    return np.random.default_rng(seed).standard_normal(L)


def _np_gen_uniform(seed, L):
    return np.random.default_rng(seed).random(L)


def _py_gauss(seed, L):
    r = random.Random(seed)
    return np.array([r.gauss(0.0, 1.0) for _ in range(L)])


def _py_uniform(seed, L):
    r = random.Random(seed)
    return np.array([r.random() for _ in range(L)])


def _matlab_rand(seed, L):
    """MATLAB rand after rng(seed) with the default Mersenne Twister.

    Same generator and 53-bit doubles as NumPy's legacy RandomState; MATLAB's
    rng(0) and `rng default` both mean seed 5489. Values are the column-major
    stream, i.e. what rand(L, 1) returns.
    """
    return np.random.RandomState(5489 if seed == 0 else seed).random_sample(L)


def _r_mt_key(seed):
    """R's set.seed() for the default Mersenne-Twister: 50 LCG scrambles, then
    625 LCG draws fill .Random.seed; the first slot becomes mti=624."""
    s = seed & 0xFFFFFFFF
    for _ in range(50):
        s = (69069 * s + 1) & 0xFFFFFFFF
    out = []
    for _ in range(625):
        s = (69069 * s + 1) & 0xFFFFFFFF
        out.append(s)
    return np.array(out[1:], dtype=np.uint32)


def _r_unif_raw(seed, n):
    bg = np.random.MT19937()
    bg.state = {"bit_generator": "MT19937", "state": {"key": _r_mt_key(seed), "pos": 624}}
    u = bg.random_raw(n).astype(np.float64) * 2.3283064365386963e-10
    i2 = 2.328306437080797e-10
    u = np.where(u <= 0.0, 0.5 * i2, u)
    return np.where(1.0 - u <= 0.0, 1.0 - 0.5 * i2, u)


def _r_runif(seed, L):
    return _r_unif_raw(seed, L)


def _r_rnorm(seed, L):
    """R's default rnorm (Inversion): two uniforms per normal, then qnorm."""
    from scipy.special import ndtri
    u = _r_unif_raw(seed, 2 * L)
    big = 134217728.0
    return ndtri((np.floor(big * u[0::2]) + u[1::2]) / big)


# name -> (generator call a user would write, function)
STREAMS = {
    "numpy.RandomState.randn": ("np.random.seed(s); np.random.randn(n)", _np_legacy_normal),
    "numpy.RandomState.rand": ("np.random.seed(s); np.random.rand(n)", _np_legacy_uniform),
    "numpy.default_rng.standard_normal": ("np.random.default_rng(s).standard_normal(n)", _np_gen_normal),
    "numpy.default_rng.random": ("np.random.default_rng(s).random(n)", _np_gen_uniform),
    "python.random.gauss": ("random.seed(s); [random.gauss(0,1) for _ in range(n)]", _py_gauss),
    "python.random.random": ("random.seed(s); [random.random() for _ in range(n)]", _py_uniform),
    "R.rnorm": ("set.seed(s); rnorm(n)", _r_rnorm),
    "R.runif": ("set.seed(s); runif(n)", _r_runif),
    "MATLAB.rand": ("rng(s); rand(n, 1)", _matlab_rand),
}

# MATLAB randn: Blacklight's port, loaded from their file at run time (see matlab_randn_loader.py).
try:
    from matlab_randn_loader import load as _load_matlab_randn
    _mrandn = _load_matlab_randn()
except Exception:
    _mrandn = None
if _mrandn is not None:
    STREAMS["MATLAB.randn"] = ("rng(s); randn(n, 1)", lambda seed, L: _mrandn(seed, L))

# Known outputs from R itself, checked by test_seedlib.py
R_REFERENCE = {
    ("R.runif", 42): [0.9148060, 0.9370754, 0.2861395],
    ("R.rnorm", 42): [1.3709584, -0.5646982, 0.3631284],
    ("R.rnorm", 1): [-0.6264538, 0.1836433, -0.8356286],
}

# Known outputs from MATLAB itself (rng default / rng(0), and rng(1)), checked by test_seedlib.py
MATLAB_REFERENCE = {
    ("MATLAB.rand", 0): [0.8147237, 0.9057919, 0.1269868, 0.9133759, 0.6323592],
    ("MATLAB.rand", 1): [0.4170220, 0.7203245, 0.0001144],
    ("MATLAB.randn", 0): [0.5377, 1.8339, -2.2588, 0.8622, 0.3188,
                          -1.3077, -0.4336, 0.3426, 3.5784, 2.7694],   # documented to 4 decimals
}


def same_output(name: str, seed: int) -> list[str]:
    """Other common calls that give exactly the same numbers, so a match cannot tell which was used.

    MATLAB rand and NumPy's legacy rand are the same generator. They differ only at seed 0, which
    MATLAB turns into 5489.
    """
    if name == "MATLAB.rand":
        return [f"numpy.RandomState.rand seed {5489 if seed == 0 else seed}"]
    if name == "numpy.RandomState.rand":
        return ([f"MATLAB.rand seed {seed}"] if seed else []) + (["MATLAB.rand seed 0"] if seed == 5489 else [])
    return []


def stream(name: str, seed: int, length: int = STREAM_LEN) -> np.ndarray:
    return STREAMS[name][1](seed, length)


def build(path: str | Path = "seedlib.npz", n_seeds: int = N_SEEDS, length: int = STREAM_LEN):
    """Build and cache every stream for seeds 0..n_seeds-1."""
    names = list(STREAMS)
    data = np.empty((len(names), n_seeds, length), dtype=np.float64)
    for i, name in enumerate(names):
        for s in range(n_seeds):
            data[i, s] = stream(name, s, length)
    np.savez(path, data=data, names=np.array(names))
    return names, data


def load(path: str | Path = "seedlib.npz"):
    z = np.load(path)
    return list(z["names"]), z["data"]


if __name__ == "__main__":
    import sys
    import time

    t = time.time()
    names, data = build(sys.argv[1] if len(sys.argv) > 1 else "seedlib.npz")
    print(f"built {len(names)} streams x {data.shape[1]} seeds x {data.shape[2]} values in {time.time()-t:.1f}s")
