"""Repeat-author analysis with a chance comparison (req:repeat-author-signal).

Lead author = last-position author, plus any author OpenAlex marks corresponding.
Authors are matched by OpenAlex author ID, never by name.

Chance comparison, two ways:
  A. Set level: for each (journal, year) group of flagged papers, draw random
     articles from the same journal and year (R replicates, same group sizes),
     and count how many lead authors recur in each replicate vs the flagged set.
  B. Author level: for each lead author on 2+ flagged papers, count their
     papers in the same journal-years; the expected number of flagged papers
     is the sum, over those papers, of the share of that journal-year that was
     flagged. Poisson tail P(X >= observed) gives how surprising the repeat is.

usage: python3 -I repeat_authors.py <flagged_openalex.json> <out_dir>
"""
import collections
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.openalex.org/works"
R = 5


def get(url, tries=7):
    """GET with backoff; OpenAlex sometimes refuses bursts (401/429) for a while."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def q(filt, **params):
    p = "&".join(f"{k.replace('_', '-')}={v}" for k, v in params.items())
    return f"{API}?filter={urllib.parse.quote(filt, safe=':,|/')}&{p}"


def leads(work):
    out = set()
    for a in work.get("authorships", []):
        aid = (a.get("author") or {}).get("id")
        if aid and (a.get("author_position") == "last" or a.get("is_corresponding")):
            out.add(aid)
    return out


def source_of(work):
    s = ((work.get("primary_location") or {}).get("source") or {})
    return s.get("id"), s.get("display_name")


def poisson_tail(k, lam):
    if lam <= 0:
        return 0.0 if k > 0 else 1.0
    return max(0.0, 1.0 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k)))


def main(path, out_dir):
    recs = [r for r in json.load(open(path)) if r["work"]]
    works = [r["work"] for r in recs]
    flagged_ids = {w["id"] for w in works}

    # --- flagged set: lead-author counts
    lead_count = collections.Counter()
    papers_of = collections.defaultdict(list)
    names = {}
    for w in works:
        for a in w.get("authorships", []):
            aid = (a.get("author") or {}).get("id")
            if aid:
                names[aid] = a["author"].get("display_name")
        for aid in leads(w):
            lead_count[aid] += 1
            papers_of[aid].append(w["id"])
    repeat = {a: n for a, n in lead_count.items() if n >= 2}

    # --- A. matched random controls
    groups = collections.defaultdict(list)
    for w in works:
        sid, _ = source_of(w)
        if sid:
            groups[(sid.split("/")[-1], w["publication_year"])].append(w["id"])
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(out_dir, "controls_cache.json")
    cached = json.load(open(cache)) if os.path.exists(cache) else {}
    group_size = {}
    reps = [[] for _ in range(R)]
    for n_done, ((sid, yr), members) in enumerate(groups.items(), 1):
        k = len(members)
        key = f"{sid}|{yr}"
        if key not in cached:
            filt = f"primary_location.source.id:{sid},publication_year:{yr},type:article"
            d = get(q(filt, sample=min(200, k * R + 5), seed=20261215, per_page=200,
                      select="id,authorships"))
            cached[key] = {"count": d["meta"]["count"],
                           "works": [{"id": w["id"], "authorships": w["authorships"]} for w in d["results"]]}
            time.sleep(0.1)
            if n_done % 25 == 0:
                json.dump(cached, open(cache, "w")); print(f"controls {n_done}/{len(groups)}", flush=True)
        group_size[(sid, yr)] = cached[key]["count"]
        pool = [w for w in cached[key]["works"] if w["id"] not in flagged_ids]
        for r in range(R):
            reps[r].extend(pool[r * k:(r + 1) * k])
    json.dump(cached, open(cache, "w"))
    rep_stats = []
    for rep in reps:
        c = collections.Counter(a for w in rep for a in leads(w))
        rep_stats.append({"papers": len(rep), "lead_authors_on_2plus": sum(1 for n in c.values() if n >= 2),
                          "max_papers_one_author": max(c.values()) if c else 0})

    # --- B. per-author expectation for repeat lead authors
    share = {g: len(m) / group_size[g] for g, m in groups.items() if group_size.get(g)}
    per_author = []
    acache_path = os.path.join(out_dir, "author_cache.json")
    acache = json.load(open(acache_path)) if os.path.exists(acache_path) else {}
    for aid, n in sorted(repeat.items(), key=lambda x: -x[1]):
        # all of this author's articles (paged by page number), then count those in flagged journal-years
        if aid not in acache:
            items, page = [], 1
            while True:
                d = get(q(f"authorships.author.id:{aid.split('/')[-1]},type:article", per_page=200,
                          page=page, select="id,publication_year,primary_location"))
                for w in d["results"]:
                    sid, _ = source_of(w)
                    items.append([sid.split("/")[-1] if sid else None, w["publication_year"]])
                if len(d["results"]) < 200 or page >= 50:
                    break
                page += 1
                time.sleep(0.2)
            acache[aid] = items
            json.dump(acache, open(acache_path, "w"))
            time.sleep(0.3)
        lam, base = 0.0, 0
        for sid, yr in acache[aid]:
            g = (sid, yr)
            if g in share:
                base += 1; lam += share[g]
        per_author.append({"author_id": aid, "name": names.get(aid), "flagged_papers": n,
                           "papers_in_same_journal_years": base, "expected_flagged": round(lam, 3),
                           "p_chance": poisson_tail(n, lam), "flagged_work_ids": papers_of[aid]})

    summary = {"flagged_papers": len(works), "groups": len(groups),
               "flagged_lead_authors": len(lead_count),
               "flagged_lead_authors_on_2plus": len(repeat),
               "flagged_max_papers_one_author": max(lead_count.values()),
               "controls": rep_stats}
    json.dump({"summary": summary, "authors": per_author}, open(os.path.join(out_dir, "repeat_authors.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("\nrepeat lead authors (flagged papers / papers in same journal-years / expected / P chance):")
    for a in per_author:
        print(f"  {a['flagged_papers']} / {a['papers_in_same_journal_years']} / {a['expected_flagged']} / {a['p_chance']:.2g}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
