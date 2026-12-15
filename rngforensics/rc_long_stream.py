"""Root-cause check: do flagged-paper columns match MATLAB streams beyond the library's 2,000 draws?

For each numeric column (first BLOCK values, in the given form), Pearson r against
every window of a long MATLAB stream (seed 0), by FFT. Prints the best r and where.
usage: python3 -I rc_long_stream.py <xlsx> <sheet> <randn|rand> <raw|log|frac> [length]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, openpyxl
from scipy.signal import fftconvolve
import seedlib
path, sheet, gen, form = sys.argv[1:5]
L = int(sys.argv[5]) if len(sys.argv) > 5 else 200000
s = seedlib.stream("MATLAB." + gen, 0, L)
ws = openpyxl.load_workbook(path, read_only=True, data_only=True)[sheet]
cols = list(zip(*ws.iter_rows(values_only=True)))
for c, col in enumerate(cols, 1):
    v = [x for x in col if isinstance(x, (int, float))][:150]
    if len(v) < 12: continue
    x = np.array(v, float)
    if form == "log":
        if (x <= 0).any(): continue
        x = np.log(x)
    elif form == "frac":
        x = x - np.floor(x)
    if x.std() == 0: continue
    n = x.size; z = (x - x.mean()) / x.std()
    dot = fftconvolve(s, z[::-1], mode="valid")
    c1 = np.cumsum(np.r_[0, s]); c2 = np.cumsum(np.r_[0, s * s])
    m1 = (c1[n:] - c1[:-n]) / n; var = (c2[n:] - c2[:-n]) / n - m1 ** 2
    r = dot / (n * np.sqrt(np.maximum(var, 1e-300)))
    k = int(np.argmax(np.abs(r)))
    print(f"col {c:>3} n={n:>3}: best |r| {abs(r[k]):.5f} at draw {k}")
