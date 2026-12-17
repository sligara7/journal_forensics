"""Screen every spreadsheet fetched by corpus_fetch.py: fast mode first, then the full screen on files with a match.

  python3 -I corpus_screen.py <corpus dir> <seedlib.npz> [--start <startmatch folder>] [--full-after]
                              [--workers 2] [--limit 900] [--full-limit 3600]

Writes <corpus>/reports/<pmcid>/<file>.html (fast mode), <corpus>/summary.csv (one row per file: columns, how
many could be tested, matches by kind, questions, seconds) and, with --full-after, a full-mode report beside
the fast one (<file>.full.html) for every file where fast mode found anything. Files already in the summary
are skipped, so a run can be resumed. Each file is screened in a child process (forked after the library is
loaded, so the children share it) and stopped after --limit seconds (--full-limit for the full screen); a file
stopped that way is listed with the error "time limit", to be looked at by hand.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matcher  # noqa: E402
import screen  # noqa: E402
import seedlib  # noqa: E402
import startmatch  # noqa: E402

FIELDS = ["pmcid", "file", "columns", "tested", "seed_matches", "copy_matches", "questions", "seconds", "error"]


def _row(pmcid, f, records, asked, secs, err=""):
    return {"pmcid": pmcid, "file": f.name, "columns": len(records),
            "tested": sum(r.result in (screen.MATCH, screen.NOTHING) for r in records),
            "seed_matches": sum(1 for r in records for m in r.matches if m["check"] in ("seed", "sorted")),
            "copy_matches": sum(1 for r in records for m in r.matches if m["check"] == "copies"),
            "questions": len(asked), "seconds": round(secs, 1), "error": err}


def _child(q, f, out, eng, full_out=None):
    pmcid, t = f.parent.name, time.time()
    try:
        info, records, asked = screen.run(f, eng)
        screen.write(out, info, records, asked)
        row = _row(pmcid, f, records, asked, time.time() - t)
    except SystemExit as e:                      # the screen stops on files it cannot read
        row = _row(pmcid, f, [], [], time.time() - t, str(e)[:200])
    except Exception as e:                       # one bad file must not stop the run
        row = _row(pmcid, f, [], [], time.time() - t, f"{type(e).__name__}: {e}"[:200])
    q.put(row)


def _limited(ctx, f, out, eng, limit):
    """Screen one file in a child process; its summary row, or a 'time limit' row."""
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(q, f, out, eng))
    t = time.time()
    p.start()
    row = None
    while row is None and p.is_alive() and time.time() - t < limit:
        try:
            row = q.get(timeout=5)
        except Exception:
            pass
    if row is None:
        try:
            row = q.get(timeout=1)
        except Exception:
            pass
    if p.is_alive():
        p.terminate()
    p.join(5)
    return row or _row(f.parent.name, f, [], [], time.time() - t, "time limit" if time.time() - t >= limit else
                       f"child process ended (exit {p.exitcode})")


def run(corpus, library, start=None, full_after=False, workers=2, limit=900, full_limit=3600):
    corpus = Path(corpus)
    names, data = seedlib.load(library)
    deep = matcher.DeepIndex(names)
    st = startmatch.StartIndex(start) if start else None
    fast = screen.Engine(names, data, deep, st, fast=True)
    full = screen.Engine(names, data, deep, st) if full_after else None
    summary = corpus / "summary.csv"
    seen = set()
    if summary.exists():
        with open(summary, newline="") as fh:
            seen = {(r["pmcid"], r["file"]) for r in csv.DictReader(fh)}
    fh = open(summary, "a", newline="")
    w = csv.DictWriter(fh, FIELDS)
    if not seen:
        w.writeheader()
    ctx = mp.get_context("fork")
    todo = [f for f in sorted((corpus / "files").glob("*/*"))
            if (f.parent.name, f.name) not in seen and f.suffix.lower() in (".xlsx", ".csv")]

    def one(f):
        out = corpus / "reports" / f.parent.name / (f.stem + ".html")
        out.parent.mkdir(parents=True, exist_ok=True)
        row = _limited(ctx, f, out, fast, limit)
        if full is not None and (row["seed_matches"] or row["copy_matches"]):
            r2 = _limited(ctx, f, out.with_name(f.stem + ".full.html"), full, full_limit)
            row["error"] = (row["error"] + " " + ("full: " + r2["error"] if r2["error"] else "full screen done")).strip()
        return row

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max(1, workers)) as pool:
        for row in pool.map(one, todo):
            w.writerow(row)
            fh.flush()
            print(f"{row['pmcid']}/{row['file']}: {row['columns']} columns, {row['seed_matches']} seed, "
                  f"{row['copy_matches']} copy, {row['questions']} questions, {row['seconds']} s {row['error']}", flush=True)
    fh.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus"); ap.add_argument("library"); ap.add_argument("--start")
    ap.add_argument("--full-after", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=float, default=900)
    ap.add_argument("--full-limit", type=float, default=3600)
    a = ap.parse_args()
    run(a.corpus, a.library, a.start, a.full_after, a.workers, a.limit, a.full_limit)


if __name__ == "__main__":
    main()
