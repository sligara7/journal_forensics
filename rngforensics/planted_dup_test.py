"""Planted-duplicate test (design verification ver:planted-duplicate-test).

Builds synthetic Seahorse-style Glycolysis Stress Test tables: a time column,
20 timepoints, ~30 wells in 3 groups, each well = group curve x well scale +
noise, rounded. Wells in a group are deliberately similar (high correlation),
which is the realistic false-alarm hazard. Also includes two blank wells that
are identical constants, which must NOT be reported.

Each planted table gets one copy of one kind:
  exact    whole well copied
  scaled   whole well x constant, re-rounded
  offset   whole well + constant, re-rounded
  partial  a stretch of 6-12 rows copied at the same rows
  shifted  a stretch of 6-12 rows copied to different rows
Clean tables have no copies. Reports detection per kind and false matches.
"""
from __future__ import annotations

import csv
import sys
from multiprocessing import Pool

import numpy as np

import selfmatch

T = np.array([1.31 + i * (124.68 - 1.31) / 19 for i in range(20)])
KINDS = ["exact", "scaled", "offset", "partial", "shifted"]


def group_curve(rng):
    base = rng.uniform(8, 25)
    glu = base * rng.uniform(1.8, 3.0)
    oli = glu * rng.uniform(1.2, 1.6)
    c = np.empty(20)
    c[:3], c[3:6], c[6:9], c[9:] = base, glu, oli, base * rng.uniform(0.8, 1.0)
    return c


def make_table(rng, kind, noise=None, decimals=None):
    n_, d_ = rng.choice([0.05, 0.3, 1.0]), int(rng.choice([1, 2, 6]))
    noise = n_ if noise is None else noise
    decimals = d_ if decimals is None else decimals
    groups = [group_curve(rng) for _ in range(3)]
    wells = []
    for g in groups:
        for _ in range(int(rng.integers(8, 12))):
            wells.append(np.round(g * rng.normal(1, 0.12) + rng.normal(0, noise, 20), decimals))
    blank = np.zeros(20)
    cols = [np.round(T, 2)] + wells + [blank, blank.copy()]
    plant = None
    if kind != "clean":
        nw = len(wells)
        a_ = int(rng.integers(1, nw + 1)); b_ = int(rng.integers(1, nw + 1))
        while b_ == a_:
            b_ = int(rng.integers(1, nw + 1))
        src = cols[a_]
        dst = cols[b_].copy()
        L = 20; s1 = s2 = 0
        if kind == "exact":
            dst = src.copy()
        elif kind == "scaled":
            dst = np.round(src * rng.uniform(0.5, 2.0), decimals)
        elif kind == "offset":
            dst = np.round(src + rng.uniform(-10, 10), decimals)
        else:
            L = int(rng.integers(6, 13))
            s1 = int(rng.integers(0, 20 - L + 1))
            s2 = s1 if kind == "partial" else int(rng.choice([s for s in range(0, 20 - L + 1) if s != s1]))
            dst[s2:s2 + L] = src[s1:s1 + L]
        cols[b_] = dst
        plant = dict(src_col=a_, dst_col=b_, length=L, src_row=s1, dst_row=s2)
    table = np.column_stack(cols)
    steps = [0.01] + [10.0 ** -decimals] * (len(cols) - 1)
    return table, steps, dict(noise=noise, decimals=decimals, n_cols=len(cols)), plant


def run_one(args):
    k, kind, seed = args
    rng = np.random.default_rng(seed)
    table, steps, info, plant = make_table(rng, kind)
    copies = selfmatch.find_copies(table, steps)
    flagged = [c for c in copies if c.flagged]
    hit = False
    false = flagged
    if plant:
        pair = {plant["src_col"], plant["dst_col"]}
        mine = [c for c in flagged if {c.source_col, c.copy_col} == pair]
        hit = bool(mine)
        false = [c for c in flagged if {c.source_col, c.copy_col} != pair]
        best = max(mine, key=lambda c: c.length) if mine else None
    else:
        best = None
    return dict(case=k, kind=kind, noise=info["noise"], decimals=info["decimals"],
                planted_length=plant["length"] if plant else "", detected=hit,
                found_length=best.length if best else "", found_kind=best.kind if best else "",
                found_strength=round(best.strength, 2) if best else "",
                false_matches=len(false), false_detail="; ".join(
                    f"cols {c.source_col}-{c.copy_col} len {c.length} {c.kind} s={c.strength:.1f}" for c in false))


def main(n_per_kind=40, n_clean=100, out="planted_dup_results.csv"):
    jobs, k = [], 0
    for kind in KINDS:
        for _ in range(int(n_per_kind)):
            jobs.append((k, kind, 900000 + k)); k += 1
    for _ in range(int(n_clean)):
        jobs.append((k, "clean", 900000 + k)); k += 1
    with Pool(2) as pool:
        rows = list(pool.imap_unordered(run_one, jobs, chunksize=4))
    rows.sort(key=lambda r: r["case"])
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0])); wr.writeheader(); wr.writerows(rows)

    print(f"{'kind':8} detected   (exact-kind label ok)")
    for kind in KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        det = sum(r["detected"] for r in rs)
        print(f"{kind:8} {det}/{len(rs)}")
    for d in (1, 2, 6):
        rs = [r for r in rows if r["kind"] != "clean" and r["decimals"] == d]
        print(f"  decimals={d}: {sum(r['detected'] for r in rs)}/{len(rs)}")
    fm = sum(r["false_matches"] for r in rows)
    clean_fm = sum(r["false_matches"] for r in rows if r["kind"] == "clean")
    print(f"false matches: {fm} in all {len(rows)} tables ({clean_fm} in {n_clean} clean tables)")
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
