"""Fetch OpenAlex records for the DOIs in Blacklight's seeded_in_paper.csv.

usage: python3 -I openalex_fetch.py <seeded_in_paper.csv> <out.json>
Writes one record per CSV row (in CSV order), with the OpenAlex work or null.
"""
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.openalex.org/works"
FIELDS = "id,doi,title,publication_year,cited_by_count,counts_by_year,authorships,primary_location,type"


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # rate limit or transient error
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def doi_of(link):
    m = re.search(r"10\.\d{4,9}/[^\s\"<>]+", link or "")
    return m.group(0).rstrip(".,);").lower() if m else None


def main(csv_path, out_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    dois = [doi_of(r["paper_link"]) for r in rows]
    found = {}
    todo = [d for d in dict.fromkeys(dois) if d]
    for i in range(0, len(todo), 40):
        batch = todo[i:i + 40]
        filt = "doi:" + "|".join(batch)
        url = f"{API}?filter={urllib.parse.quote(filt, safe=':|/')}&select={FIELDS}&per-page=50"
        for w in get(url)["results"]:
            found[(w.get("doi") or "").lower().replace("https://doi.org/", "")] = w
        time.sleep(0.2)
    out = [{"row": k, "doi": d, "csv": rows[k], "work": found.get(d)} for k, d in enumerate(dois)]
    json.dump(out, open(out_path, "w"))
    print(f"{sum(1 for o in out if o['work'])}/{len(out)} DOIs found in OpenAlex")


if __name__ == "__main__":
    main(*sys.argv[1:3])
