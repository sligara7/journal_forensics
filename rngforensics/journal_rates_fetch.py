"""Collect what is needed to compare flagged papers per journal with papers that could be flagged.

One rule on both sides (dec:idea-editors-in-common, option 3): a paper counts only if it is in PubMed
Central's open-access set and has a spreadsheet (xlsx, xlsm, xls, csv, tsv) among its files.

  flagged    Blacklight's 500 papers, looked up by DOI
  journals   for each journal with MIN_FLAGGED or more eligible flagged papers: articles per year are
             counted, and a random sample of them is checked for spreadsheets
  all PMC    the same for the whole open-access set, sampled by random PMC number (comparison group)

usage: python3 -I journal_rates_fetch.py <seeded_in_paper.csv> <out.json> [sample_per_journal_year] [sample_all_per_year]
Sources: NCBI E-utilities and DOI converter (counts, ids, publication years; 3 requests a second) and the
PMC open-data bucket (file lists). No key needed.
"""
import collections
import csv
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
IDCONV = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
YEARS = range(2021, 2027)
OA = "open access[filter]"
CAP = 9999                                # most ids one search returns
SHEET = re.compile(r"\.(xlsx|xlsm|xls|csv|tsv)$", re.I)
ARCHIVE = re.compile(r"\.(zip|rar|7z|gz)$", re.I)
MIN_FLAGGED = 5
PMC_RANGE = (7_500_000, 13_900_000)       # PMC numbers issued from late 2020 to December 2026
SEED = 20261215
# names NCBI files a journal under, where they differ from Blacklight's
NCBI_NAME = {"Journal of Clinical Investigation": "J Clin Invest"}


def get(url, data=None, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, data=data, timeout=60) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def search(term, retmax=0):
    """(number of articles, up to retmax PMC numbers) for an NCBI query."""
    data = urllib.parse.urlencode({"db": "pmc", "retmode": "json", "retmax": retmax, "term": term}).encode()
    for k in range(6):
        time.sleep(0.4)
        d = json.loads(get(ESEARCH, data), strict=False).get("esearchresult", {})
        if "count" in d:
            return int(d["count"]), d["idlist"]
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"no answer for {term[:80]}")


def files(num):
    """Spreadsheets, their total bytes, archives and files in all, in the latest version of one article."""
    q = urllib.parse.urlencode({"list-type": 2, "prefix": f"PMC{num}."})
    names = [(c.find(NS + "Key").text, int(c.find(NS + "Size").text))
             for c in ET.fromstring(get(S3 + "?" + q)).iter(NS + "Contents")]
    last = max((int(re.match(r"PMC\d+\.(\d+)/", n).group(1)) for n, _ in names), default=0)
    names = [(n, s) for n, s in names if n.startswith(f"PMC{num}.{last}/")]
    sheets = [s for n, s in names if SHEET.search(n)]
    return {"sheets": len(sheets), "bytes": sum(sheets), "archives": sum(bool(ARCHIVE.search(n)) for n, _ in names),
            "files": len(names)}


def doi_of(link):
    m = re.search(r"10\.\d{4,9}/[^\s\"<>]+", link or "")
    return m.group(0).rstrip(".,);").lower() if m else None


def flagged(path, pool):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    out = [{"doi": doi_of(r["paper_link"]), "journal": r["journal"], "csv_year": int(r["year"])} for r in rows]
    num = {}
    for i in range(0, len(out), 100):
        q = urllib.parse.urlencode({"ids": ",".join(o["doi"] for o in out[i:i + 100] if o["doi"]), "format": "json"})
        for r in json.loads(get(f"{IDCONV}?{q}"))["records"]:
            if r.get("pmcid"):
                num[r["requested-id"].lower()] = r["pmcid"][3:]
        time.sleep(0.4)
    have = []
    for o in out:
        o["pmc"] = num.get(o["doi"]); o["year"] = None
        if o["pmc"]:
            have.append(o)
    for y in YEARS:                       # the same year definition as the counts
        ids = set()
        for i in range(0, len(have), 200):
            part = " OR ".join(f"{o['pmc']}[uid]" for o in have[i:i + 200])
            ids |= set(search(f"({part}) AND {y}[pdat] AND {OA}", 500)[1])
        for o in have:
            if o["pmc"] in ids and o["year"] is None:
                o["year"] = y
    have = [o for o in have if o["year"]]
    for o, f in zip(have, pool.map(lambda o: files(o["pmc"]), have)):
        o.update(f)
    return out


def journal_ids(journal, year):
    journal = NCBI_NAME.get(journal, journal)
    total, ids = search(f'"{journal}"[jour] AND {year}[pdat] AND {OA}', CAP)
    if total <= CAP:
        return total, sorted(set(ids))
    got = set()
    for m in range(1, 13):
        c, part = search(f'"{journal}"[jour] AND {year}/{m:02d}[pdat] AND {OA}', CAP)
        if c > CAP:
            print(f"  note: {journal} {year}-{m:02d} has {c} articles, only {CAP} can be sampled")
        got |= set(part)
    return total, sorted(got)


def main(csv_path, out_path, n_journal=200, n_all=1500):
    n_journal, n_all = int(n_journal), int(n_all)
    save = lambda: json.dump(out, open(out_path, "w"))
    with ThreadPoolExecutor(8) as pool:
        F = flagged(csv_path, pool)
        ok = [o for o in F if o.get("sheets")]
        out = {"flagged": F, "journals": {}, "all": {}}
        print(f"flagged {len(F)}; in PMC {sum(bool(o['pmc']) for o in F)}; open access {YEARS[0]}-{YEARS[-1]} "
              f"{sum(bool(o['year']) for o in F)}; with a spreadsheet {len(ok)}", flush=True)
        save()
        for j in [j for j, c in collections.Counter(o["journal"] for o in ok).most_common() if c >= MIN_FLAGGED]:
            for y in YEARS:
                total, ids = journal_ids(j, y)
                if not ids:
                    raise SystemExit(f"NCBI lists no articles for {j} {y}: add its name there to NCBI_NAME")
                rng = random.Random(f"{SEED} {j} {y}")      # own seed: one journal cannot change another's sample
                fs = list(pool.map(files, rng.sample(ids, min(n_journal, len(ids)))))
                out["journals"].setdefault(j, {})[y] = {"articles": total, "ids": len(ids), "sample": fs}
                print(f"{j} {y}: {total} articles ({len(ids)} ids), {sum(f['sheets'] > 0 for f in fs)}/{len(fs)} "
                      "with a spreadsheet", flush=True)
            save()
        for y in YEARS:
            total, pick, tried = search(f"{y}[pdat] AND {OA}")[0], [], 0
            rng = random.Random(f"{SEED} all {y}")
            while len(pick) < n_all:
                nums = [rng.randrange(*PMC_RANGE) for _ in range(300)]; tried += 300
                pick += search(f"({' OR '.join(f'{k}[uid]' for k in nums)}) AND {y}[pdat] AND {OA}", 500)[1]
            fs = list(pool.map(files, pick[:n_all]))
            out["all"][y] = {"articles": total, "tried": tried, "sample": fs}
            print(f"all PMC {y}: {total} articles, {sum(f['sheets'] > 0 for f in fs)}/{len(fs)} with a spreadsheet", flush=True)
            save()


if __name__ == "__main__":
    main(*sys.argv[1:5])
