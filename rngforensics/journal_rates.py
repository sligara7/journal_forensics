"""Flagged papers per 1,000 papers that could be flagged, by journal (dec:idea-editors-in-common, option 3).

Reads journal_rates_fetch.py's output. Both sides use one rule: open access in PMC, with a spreadsheet.

  eligible  = articles in the journal-year x share of the random sample that has a spreadsheet
  expected  = flagged papers the journal would have at the rate of the REST of PMC in the same years
  ratio     = flagged / expected. 1 means the journal is flagged as often as the rest.
  by size   = the same, also matched on total spreadsheet size (bigger files give a scan more to find)

  like with like = Nature Communications against PEERS pooled, the other journals here that ask authors for
              the data behind each figure as a spreadsheet. Elsewhere a spreadsheet is often a supplementary
              table, which gives a scan less to find. Added after the first result was seen.
  archives  = the main ratio again, also counting papers whose only data file is a zip or similar

95% ranges come from redrawing both the flagged counts (Poisson) and the spreadsheet samples (bootstrap).

usage: python3 -I journal_rates.py <rates.json> <out.json>
"""
import collections
import json
import sys

import numpy as np

DRAWS = 4000
FOCUS = "Nature Communications"
PEERS = ["Nature", "Communications Biology", "Journal of Clinical Investigation", "JCI Insight"]
N_SIZE = 4


def focus_ratio(D, reference, archives=False):
    """Flag rate of FOCUS over that of a reference (list of journals, or "rest" of PMC), matched on year."""
    rng = np.random.default_rng(1)
    years = sorted(D["all"])
    counts_as = lambda f: f["sheets"] > 0 or (archives and f["archives"] > 0)

    def eligible(block):
        est, dr = [], []
        for y in years:
            b = block[y]; n = len(b["sample"]); k = sum(counts_as(f) for f in b["sample"])
            est.append(b["articles"] * k / n); dr.append(b["articles"] * rng.beta(k + .5, n - k + .5, DRAWS))
        return np.array(est), np.array(dr).T

    def flagged(names):
        return np.array([sum(o["year"] == int(y) and counts_as(o) and (names is None or o["journal"] in names)
                             for o in D["flagged"] if o["year"]) for y in years], float)

    E, Ed = eligible(D["journals"][FOCUS]); F = flagged([FOCUS])
    if reference == "rest":
        A, Ad = eligible(D["all"]); Er, Erd, Fr = A - E, np.maximum(Ad - Ed, 1), flagged(None) - F
    else:
        parts = [eligible(D["journals"][j]) for j in reference]
        Er, Erd, Fr = sum(a for a, _ in parts), sum(b for _, b in parts), flagged(reference)
    # Mantel-Haenszel rate ratio over years: stable when a year has few flagged papers
    mh = lambda f, e, fr, er: (f * er / (e + er)).sum(-1) / np.maximum((fr * e / (e + er)).sum(-1), 1e-9)
    d = mh(rng.poisson(F, (DRAWS, len(years))), Ed, rng.poisson(Fr, (DRAWS, len(years))), Erd)
    return {"flagged": int(F.sum()), "eligible": round(float(E.sum())), "reference_flagged": int(Fr.sum()),
            "reference_eligible": round(float(Er.sum())), "ratio": float(mh(F, E, Fr, Er)),
            "lo": float(np.quantile(d, .025)), "hi": float(np.quantile(d, .975))}


def main(path, out_path):
    D = json.load(open(path))
    rng = np.random.default_rng(20261215)
    years = sorted(D["all"])
    Y = len(years)
    sizes = np.array([f["bytes"] for y in years for f in D["all"][y]["sample"] if f["sheets"]])
    cuts = np.quantile(sizes, np.arange(1, N_SIZE) / N_SIZE)

    def cells(block):
        """Eligible papers per year x size bin: point estimate and bootstrap draws."""
        est, draws = np.zeros((Y, N_SIZE)), np.zeros((DRAWS, Y, N_SIZE))
        for i, y in enumerate(years):
            b = block[y]; s = b["sample"]
            if not s:
                continue
            k = np.zeros(N_SIZE + 1)                      # last slot: no spreadsheet
            for f in s:
                k[np.searchsorted(cuts, f["bytes"], side="right") if f["sheets"] else N_SIZE] += 1
            est[i] = b["articles"] * k[:N_SIZE] / len(s)
            # half a paper is added to each slot so that a bin never seen in the sample is not certain to be empty
            draws[:, i] = b["articles"] * rng.dirichlet(k + 0.5 / N_SIZE, DRAWS)[:, :N_SIZE]
        return est, draws

    def counts(journal=None):
        c = np.zeros((Y, N_SIZE))
        for o in D["flagged"]:
            if o.get("sheets") and (journal is None or o["journal"] == journal):
                c[years.index(str(o["year"])), np.searchsorted(cuts, o["bytes"], side="right")] += 1
        return c

    allE, allEd = cells(D["all"])
    allF = counts()

    def ratio(F, E, Fr, Er, by_size):
        ax = () if by_size else (-1,)
        if not by_size:
            F, E, Fr, Er = (a.sum(-1) for a in (F, E, Fr, Er))
        ok = Er > 0
        rate = np.where(ok, Fr / np.where(ok, Er, 1), 0)
        exp = (E * rate).reshape(*E.shape[:E.ndim - (2 if by_size else 1)], -1).sum(-1)
        return F.reshape(*F.shape[:F.ndim - (2 if by_size else 1)], -1).sum(-1) / np.maximum(exp, 1e-9), exp

    rows = []
    for j in D["journals"]:
        E, Ed = cells(D["journals"][j]); F = counts(j)
        Fr, Er, Erd = allF - F, np.maximum(allE - E, 0), np.maximum(allEd - Ed, 0)
        Fd, Frd = rng.poisson(F, (DRAWS, Y, N_SIZE)), rng.poisson(Fr, (DRAWS, Y, N_SIZE))
        row = {"journal": j, "flagged": int(F.sum()), "articles": sum(D["journals"][j][y]["articles"] for y in years),
               "eligible": float(E.sum()), "per_1000": float(1000 * F.sum() / E.sum()),
               "rest_per_1000": float(1000 * Fr.sum() / Er.sum())}
        for name, by_size in (("year", False), ("year_size", True)):
            r, e = ratio(F, E, Fr, Er, by_size)
            d, _ = ratio(Fd, Ed, Frd, Erd, by_size)
            row[name] = {"expected": float(e), "ratio": float(r), "lo": float(np.quantile(d, .025)), "hi": float(np.quantile(d, .975))}
        row["by_year"] = {y: [int(F[i].sum()), round(float(E[i].sum()))] for i, y in enumerate(years)}
        rows.append(row)
    rows.sort(key=lambda r: -r["flagged"])
    total = {"flagged": int(allF.sum()), "eligible": float(allE.sum()), "per_1000": float(1000 * allF.sum() / allE.sum()),
             "by_year": {y: [int(allF[i].sum()), round(float(allE[i].sum()))] for i, y in enumerate(years)}}
    dropped = {"flagged_list": len(D["flagged"]), "not_in_pmc": sum(not o["pmc"] for o in D["flagged"]),
               "not_open_or_other_year": sum(bool(o["pmc"]) and not o["year"] for o in D["flagged"]),
               "no_spreadsheet": sum(bool(o["year"]) and not o.get("sheets") for o in D["flagged"])}
    focus = {}
    if FOCUS in D["journals"]:
        focus = {"rest of PMC": focus_ratio(D, "rest"), "rest of PMC, archives counted too": focus_ratio(D, "rest", True)}
        for name, ref in [("pooled journals that ask for figure data", PEERS)] + [(j, [j]) for j in PEERS]:
            if all(j in D["journals"] for j in ref):
                focus[name] = focus_ratio(D, ref)
    json.dump({"size_cuts_bytes": cuts.tolist(), "focus": FOCUS, "focus_against": focus, "all_pmc": total, "left_out": dropped, "journals": rows},
              open(out_path, "w"), indent=1)
    print("left out:", dropped)
    print(f"all PMC: {total['flagged']} flagged of {total['eligible']:,.0f} eligible = {total['per_1000']:.2f} per 1,000", total["by_year"])
    print(f"{'journal':<46}{'flagged':>8}{'eligible':>10}{'/1000':>7}{'rest':>6}   ratio, same years     ratio, same years and size")
    for r in rows:
        a, b = r["year"], r["year_size"]
        print(f"{r['journal'][:45]:<46}{r['flagged']:>8}{r['eligible']:>10,.0f}{r['per_1000']:>7.2f}{r['rest_per_1000']:>6.2f}"
              f"   {a['ratio']:5.1f} ({a['lo']:.1f}-{a['hi']:.1f})     {b['ratio']:5.1f} ({b['lo']:.1f}-{b['hi']:.1f})")
    for name, r in focus.items():
        print(f"{FOCUS} against {name}: {r['ratio']:.1f} ({r['lo']:.1f}-{r['hi']:.1f}); "
              f"{r['flagged']}/{r['eligible']:,} vs {r['reference_flagged']}/{r['reference_eligible']:,}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
