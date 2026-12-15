"""Citation reach for flagged papers (req:citation-reach-reliance, part 1), and
the citing papers of the 20 most-cited, ready for the reliance step.

usage: python3 -I citations.py <flagged_openalex.json> <out_dir>
"""
import collections
import json
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.openalex.org/works"


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def main(path, out_dir):
    recs = [r for r in json.load(open(path)) if r["work"]]
    works = [r["work"] for r in recs]
    cites = sorted((w["cited_by_count"] or 0 for w in works), reverse=True)
    total = sum(cites)
    by_year = collections.Counter()
    for w in works:
        for c in w.get("counts_by_year", []):
            by_year[c["year"]] += c["cited_by_count"]
    pub_year = collections.Counter(w["publication_year"] for w in works)
    q = lambda p: cites[int(p * (len(cites) - 1))]
    summary = {
        "papers": len(works), "total_citations": total,
        "median": q(0.5), "p90": q(0.1), "max": cites[0],
        "zero_cited": sum(1 for c in cites if c == 0),
        "top20_share": round(sum(cites[:20]) / total, 3) if total else 0,
        "at_least_100": sum(1 for c in cites if c >= 100),
        "papers_by_pub_year": dict(sorted(pub_year.items())),
        "citations_received_by_year": dict(sorted(by_year.items())),
    }
    top = sorted(works, key=lambda w: -(w["cited_by_count"] or 0))[:20]
    top_rows = []
    for w in top:
        wid = w["id"].split("/")[-1]
        filt = urllib.parse.quote(f"cites:{wid},is_oa:true", safe=":,")
        d = get(f"{API}?filter={filt}&per-page=25&sort=cited_by_count:desc"
                f"&select=id,doi,title,publication_year,type,best_oa_location")
        oa_citing = d["meta"]["count"]
        top_rows.append({
            "work_id": w["id"], "doi": w["doi"], "title": w["title"], "year": w["publication_year"],
            "journal": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
            "cited_by": w["cited_by_count"], "open_access_citing": oa_citing,
            "citing_sample": [{"id": c["id"], "doi": c.get("doi"), "title": c.get("title"),
                               "year": c.get("publication_year"), "type": c.get("type"),
                               "url": ((c.get("best_oa_location") or {}).get("landing_page_url"))}
                              for c in d["results"]],
        })
        time.sleep(0.15)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"summary": summary, "top20": top_rows}, open(os.path.join(out_dir, "citations.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("\ntop 20: cited_by / open-access citing / year / journal")
    for t in top_rows:
        print(f"  {t['cited_by']:>5} / {t['open_access_citing']:>4} / {t['year']} / {t['journal']}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
