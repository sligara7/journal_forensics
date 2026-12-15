"""Citing sentences for the 20 most-cited flagged papers (req:citation-reach-reliance, part 2).

For each paper: all citations from Semantic Scholar with their citing
sentences ("contexts"); keep those that have any; draw a fixed random sample
(seed 20261215) of SAMPLE per paper for hand classification.

usage: python3 -I reliance_fetch.py <citations_results.json> <out.json>
"""
import json
import random
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}/citations"
SAMPLE = 10


def get(url, tries=8):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))   # shared unauthenticated pool: back off on 429


def main(cit_path, out_path):
    top = json.load(open(cit_path))["top20"]
    rng = random.Random(20261215)
    out = []
    for t in top:
        doi = t["doi"].replace("https://doi.org/", "")
        rows, offset = [], 0
        while offset is not None and offset < 9000:
            url = (API.format(doi=urllib.parse.quote(doi, safe="/.")) +
                   f"?fields=contexts,isInfluential,year,title,externalIds&limit=1000&offset={offset}")
            d = get(url)
            rows += d.get("data", [])
            offset = d.get("next")
            time.sleep(1.2)
        with_ctx = [r for r in rows if r.get("contexts")]
        pick = rng.sample(with_ctx, min(SAMPLE, len(with_ctx)))
        out.append({
            "doi": doi, "title": t["title"], "journal": t["journal"], "year": t["year"],
            "s2_citations": len(rows), "with_contexts": len(with_ctx),
            "influential": sum(1 for r in rows if r.get("isInfluential")),
            "sample": [{"citing_title": (p["citingPaper"].get("title") or ""),
                        "citing_year": p["citingPaper"].get("year"),
                        "citing_doi": (p["citingPaper"].get("externalIds") or {}).get("DOI"),
                        "isInfluential": p.get("isInfluential"),
                        "contexts": p["contexts"][:3]} for p in pick],
        })
        print(f"{len(rows):>4} citations, {len(with_ctx):>4} with sentences: {t['title'][:60]}", flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
