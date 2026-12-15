"""Load matlab_randn() from Blacklight's repro.py at run time, without copying it.

Blacklight's repro.py (recipe for Hoijman et al., Nature 2021) contains a Python
port of MATLAB's default randn. It carries no license, so this project does not
include its code: point BLACKLIGHT_REPRO (or the default path) at your own copy,
downloaded from
https://blacklight.science/posts/papers-report-rng-data/recipes/Ns41586-021-03200-3/repro.py

Only the part of the file before its first check is executed (imports, tables
and the function), so nothing is downloaded or read.
"""
import os

DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blacklight_code", "repro.py")
STOP = "assert np.allclose(np.round(matlab_randn"


def load(path=None):
    path = path or os.environ.get("BLACKLIGHT_REPRO") or DEFAULT
    if not os.path.exists(path):
        return None
    src = open(path, encoding="utf-8").read()
    head = src.split(STOP, 1)[0]
    ns = {"__name__": "blacklight_repro"}
    exec(compile(head, path, "exec"), ns)
    return ns["matlab_randn"]
