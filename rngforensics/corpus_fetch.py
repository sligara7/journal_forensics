"""Fetch the spreadsheet supplements of a sample of open-access papers, for screening.

  python3 -I corpus_fetch.py <out dir> [--papers 500] [--from 2019] [--to 2025] [--journals "Nat Commun,Sci Rep"] [--seed 1]

Papers: open access with supplementary files in the journals given, found with Europe PMC's search on
publication dates drawn at random from the years given (a few papers per date, so the sample is spread over
time). Each paper's file names come from its full text at Europe PMC; .xlsx and .csv files are downloaded
from the publisher's own file server (Springer Nature: static-content.springer.com), one request a second.
PMC's website answers automated downloads with a CAPTCHA, and Europe PMC's zip service was failing on
2026-12-17, so neither is used. Writes <out>/papers.csv (pmcid, doi, journal, year, title, files kept) and
<out>/files/<pmcid>/... . The data stays with whoever runs this; it is not part of the repository.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import re
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
AGENT = "journal-forensics-research/0.1 (open-source data screening)"
MAX_ZIP = 200_000_000
KEEP = (".xlsx", ".csv")
PER_DATE = 3
JOURNALS = "Nat Commun,Sci Rep,Commun Biol"


def file_url(doi, name):
    """Where the publisher serves a supplementary file, or None for publishers not handled yet."""
    if doi.startswith(("10.1038/", "10.1186/", "10.1007/")):
        return ("https://static-content.springer.com/esm/art%3A" + urllib.parse.quote(doi, safe="") +
                "/MediaObjects/" + urllib.parse.quote(name))
    return None


def _get(url, tries=6, timeout=120):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                size = int(r.headers.get("Content-Length") or 0)
                if size > MAX_ZIP:
                    return None
                return r.read(MAX_ZIP + 1)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if k == tries - 1:
                raise
        time.sleep(min(300, 10 * 2 ** k))
    return None


def search(day, journals):
    jq = " OR ".join(f'JOURNAL:"{j.strip()}"' for j in journals.split(",") if j.strip())
    q = f"OPEN_ACCESS:y AND HAS_SUPPL:y AND FIRST_PDATE:{day}" + (f" AND ({jq})" if jq else "")
    url = f"{API}/search?" + urllib.parse.urlencode({"query": q, "format": "json", "pageSize": 25, "resultType": "lite"})
    body = _get(url)
    return json.loads(body)["resultList"]["result"] if body else []


def fetch(out, papers=500, y0=2019, y1=2025, journals=JOURNALS, seed=1):
    out = Path(out)
    (out / "files").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    first, last = datetime.date(y0, 1, 1), datetime.date(y1, 12, 31)
    listing = out / "papers.csv"
    done = set()
    if listing.exists():
        with open(listing, newline="") as fh:
            done = {r["pmcid"] for r in csv.DictReader(fh)}
    fh = open(listing, "a", newline="")
    w = csv.DictWriter(fh, ["pmcid", "doi", "journal", "year", "title", "files"])
    if not done:
        w.writeheader()
    kept_papers, tried_dates = len(done), 0
    while kept_papers < papers and tried_dates < 20 * papers:
        tried_dates += 1
        day = first + datetime.timedelta(days=rng.randrange((last - first).days + 1))
        hits = [h for h in search(day.isoformat(), journals) if h.get("pmcid") and h["pmcid"] not in done]
        rng.shuffle(hits)
        for h in hits[:PER_DATE]:
            pmcid = h["pmcid"]
            done.add(pmcid)
            kept = []
            xml = _get(f"{API}/{pmcid}/fullTextXML")
            names = sorted(set(re.findall(r'xlink:href="([^"/]+\.(?:xlsx|csv))"', xml.decode("utf-8", "replace"),
                                          re.I))) if xml else []
            for name in names:
                url = file_url(h.get("doi", ""), name)
                body = _get(url) if url else None
                time.sleep(1)
                if not body or body[:2] not in (b"PK",) and not name.lower().endswith(".csv"):
                    continue                       # not a spreadsheet (an error page, or too big)
                dest = out / "files" / pmcid / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(body)
                kept.append(name)
            w.writerow({"pmcid": pmcid, "doi": h.get("doi", ""), "journal": h.get("journalTitle", ""),
                        "year": h.get("pubYear", ""), "title": (h.get("title") or "")[:200], "files": ";".join(kept)})
            fh.flush()
            if kept:
                kept_papers += 1
            print(f"{pmcid} {h.get('journalTitle', '')[:40]}: {len(kept)} spreadsheet(s); {kept_papers} papers with spreadsheets",
                  flush=True)
            time.sleep(1)
            if kept_papers >= papers:
                break
    fh.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out"); ap.add_argument("--papers", type=int, default=500)
    ap.add_argument("--from", dest="y0", type=int, default=2019); ap.add_argument("--to", dest="y1", type=int, default=2025)
    ap.add_argument("--journals", default=JOURNALS); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    fetch(a.out, a.papers, a.y0, a.y1, a.journals, a.seed)


if __name__ == "__main__":
    main()
