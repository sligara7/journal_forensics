# Bibliography results, 2026-12-15 (Blacklight's 500 flagged papers)

Source list: Blacklight `seeded_in_paper.csv` (500 rows, every row with a DOI),
looked up in OpenAlex. 498 of 500 found.

Scripts: `openalex_fetch.py` -> `repeat_authors.py`, `citations.py`.
Results: `repeat_authors_results.json` (author IDs only, no names),
`citations_results.json`.

## Repeat lead authors

Lead author = last position or corresponding, matched by OpenAlex author ID.

| | Flagged set | Matched random papers (5 replicates) |
|---|---|---|
| Papers | 498 | 383-497 each |
| Lead authors on 2+ papers | 26 | 0-3 |
| Most papers for one lead author | 26 | 2 |

Matched = same journal and same year as each flagged paper. Small journals ran
short of papers to draw, so some replicates are smaller.

Per author, expected flagged papers = sum over the author's articles in the
flagged journal-years of that journal-year's flagged share; Poisson tail;
Holm correction over the 26 authors tested.

- 8 of 26 have raw P < 0.05; **1 survives correction**: OpenAlex author
  A5015276636, on 26 flagged papers out of 46 of their articles in those
  journal-years (7.3 expected, P = 5.6e-8). 165 articles in total. One
  institution and field throughout, so not an ID-merge artefact as far as can
  be seen.
- Next smallest P = 0.0099, not significant after correction.

Per req:no-intent-claims this sets a scan priority. It is not a finding about
a person. That author's other papers have not been scanned.

## Citation reach

- 11,484 citations in total; median 6 per paper; 90th percentile 71; max 497.
- 81 papers never cited; 27 cited 100+ times.
- The 20 most-cited hold 35% of all citations; 16 of them are in Nature or
  Nature Communications.
- 359 of 498 papers were published in 2025-26, and citations per year are still
  climbing (2,935 in 2025; 5,727 so far in 2026).
- The 20 most-cited have 2,236 open-access citing papers.

## Not done yet

Reliance (sorting citing sentences into uses / builds on / mentions /
disputes): OpenAlex holds no citing sentences, so this needs another source.

## Limits

- OpenAlex author IDs can merge or split people; spot-checked only for the top author.
- Blacklight's scan favoured journals with bulk source data; matching controls on
  journal and year corrects for that only in part.
- The expected count includes the author's own flagged papers in each
  journal-year's share, which makes the test conservative.
