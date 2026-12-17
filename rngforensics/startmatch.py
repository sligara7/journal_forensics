"""Starting-window seed search: a million seeds and more, at the start of each stream only.

Most scripts that make up data set a seed and draw at once, so the first column they fill starts at the very
beginning of the generator's stream (and every column does when the seed is set again before each one). Data
laid out as an array (rand(n, k) filled row by row) puts a column at stride k from the start. So for each seed,
only the first values at strides 1-4 need to be kept: a million seeds take a few GB instead of the terabytes a
full index of their streams would.

  python3 -I startmatch.py build <out dir> [--seeds 1000000] [--workers 4]    (about 90 CPU-minutes per million)

Seeds kept: 0..N-1 and EXTRA_SEEDS (common larger seeds). A column is compared by Pearson r over its first
WIDE (16) values, or NARROW (8) when it has fewer than 16; candidates are confirmed by the exact fit of
matcher.py over the whole column, against the stream regenerated from the seed. The chance figure counts every
starting window searched. When a seed is found, the screen looks for the sheet's other columns anywhere in that
seed's stream (screen.py, Engine.follow).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matcher  # noqa: E402
import seedlib  # noqa: E402

STRIDES = (1, 2, 3, 4)
WIDE, NARROW = 16, 8
R_WIDE, R_NARROW = 0.9, 0.97    # candidate thresholds; a true match sits near 1 unless rounding is coarse
TOP_K = 20
# Common seeds above the counted range: dates, keyboard runs, constants. Measured lists (GitHub, AI scripts)
# are added by build() from seeds_common.json when it exists beside this file.
EXTRA_SEEDS = sorted({1234567, 12345678, 123456789, 1234567890, 2147483647, 8675309, 3141592, 31415926,
                      314159265, 2718281, 27182818, 1618033, 10000000, 100000000, 1000000000, 11111111,
                      99999999, 987654321, 4294967295 // 2, 42424242, 13371337, 20202020}
                     | {y * 10000 + md for y in range(2015, 2027) for md in (101, 1231)})


def common_seeds():
    f = HERE / "seeds_common.json"
    extra = set(EXTRA_SEEDS)
    if f.exists():
        extra |= {int(s) for s in json.loads(f.read_text())["seeds"]}
    return extra


def _z(w):
    w = w - w.mean(axis=-1, keepdims=True)
    sd = np.sqrt((w * w).mean(axis=-1, keepdims=True))
    return (w / np.where(sd > 0, sd, 1)).astype(np.float32)


def _rows(args):
    """First windows of one stream for a list of seeds: (strides, seeds, WIDE) and (strides, seeds, NARROW)."""
    name, seeds = args
    need = STRIDES[-1] * (WIDE - 1) + 1
    wide = np.zeros((len(STRIDES), len(seeds), WIDE), np.float32)
    narrow = np.zeros((len(STRIDES), len(seeds), NARROW), np.float32)
    for i, s in enumerate(seeds):
        x = np.asarray(seedlib.stream(name, int(s), need), float)
        for k, st in enumerate(STRIDES):
            w = x[0: st * WIDE: st]
            wide[k, i] = _z(w)
            narrow[k, i] = _z(w[:NARROW])
    return wide, narrow


def build(out, n_seeds=1_000_000, workers=4, extra=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = np.array(sorted(set(range(n_seeds)) | (common_seeds() if extra is None else set(extra))), np.int64)
    names = list(seedlib.STREAMS)
    chunks = np.array_split(seeds, max(1, len(seeds) // 20000))
    for si, name in enumerate(names):
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_rows, [(name, c) for c in chunks]))
        np.save(out / f"wide_{si}.npy", np.concatenate([p[0] for p in parts], axis=1))
        np.save(out / f"narrow_{si}.npy", np.concatenate([p[1] for p in parts], axis=1))
        print(f"{name}: {len(seeds):,} seeds", flush=True)
    np.save(out / "seeds.npy", seeds)
    (out / "meta.json").write_text(json.dumps({"names": names, "strides": list(STRIDES), "wide": WIDE,
                                               "narrow": NARROW, "n_counted": n_seeds,
                                               "extra": [int(s) for s in seeds[seeds >= n_seeds]]}))


class StartIndex:
    """The kept starting windows, ready to search; also regenerates any window for the exact fit."""
    source = "start"

    def __init__(self, path):
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        self.names = [n for n in meta["names"]]
        self.usable = [i for i, n in enumerate(self.names) if n in seedlib.STREAMS]
        self.seeds = np.load(path / "seeds.npy")
        self.n_counted, self.extra = meta["n_counted"], meta["extra"]
        self.wide = {i: np.load(path / f"wide_{i}.npy") for i in self.usable}
        self.narrow = {i: np.load(path / f"narrow_{i}.npy") for i in self.usable}
        self._cache = {}

    def windows(self):
        return len(self.usable) * len(STRIDES) * len(self.seeds)

    def window(self, si, seed, off, stride, n):
        key = (si, seed)
        need = off + stride * (n - 1) + 1
        if key not in self._cache or self._cache[key].size < need:
            self._cache[key] = np.asarray(seedlib.stream(self.names[si], int(seed), max(need, 2000)), float)
        w = self._cache[key][off: need: stride]
        return w if w.size == n else None

    def candidates(self, x):
        """[(|r|, stream index, seed, 0, stride)] for the column's first values."""
        n = x.size
        if n < NARROW:
            return []
        m, table, thr = (WIDE, self.wide, R_WIDE) if n >= WIDE else (NARROW, self.narrow, R_NARROW)
        z = _z(np.asarray(x[:m], float))
        if not z.any():
            return []
        out = []
        for si in self.usable:
            Z = table[si]
            r = (Z.reshape(-1, m) @ z) / m
            hit = np.flatnonzero(np.abs(r) >= thr)
            if hit.size > 4 * TOP_K:
                hit = hit[np.argsort(-np.abs(r[hit]))[:4 * TOP_K]]
            for j in hit:
                k, i = divmod(int(j), Z.shape[1])
                out.append((float(abs(r[j])), si, int(self.seeds[i]), 0, STRIDES[k]))
        out.sort(reverse=True)
        return out[:TOP_K]


def match(x, step, start: StartIndex, orig=None):
    """Best starting-window match for one column, or None (same Match record as matcher.match)."""
    x = np.asarray(x, float)
    n = x.size
    steps = np.broadcast_to(np.asarray(step, float), (n,)).astype(float)
    mag = np.abs(np.asarray(orig, float)) if orig is not None else np.abs(x)
    h = np.maximum(steps / 2, 8 * matcher.EPS * np.maximum(1.0, mag))
    return matcher._evaluate(x, h, start.candidates(x), start, start.names, start.windows(), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out"); b.add_argument("--seeds", type=int, default=1_000_000); b.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    build(a.out, a.seeds, a.workers)


if __name__ == "__main__":
    main()
