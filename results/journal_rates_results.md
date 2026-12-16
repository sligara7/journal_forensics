# Flagged papers per journal, 2026-12-15

Question: Nature Communications has 168 of Blacklight's 500 flagged papers. Is that only because it publishes so
many papers with data that is easy to scan?

**Answer: mostly, as far as this can show.** It is flagged about 6 times as often as the rest of PubMed Central per
paper with a spreadsheet, so it is not volume alone. Most of that gap goes away against journals that, like it, ask
for the data behind each figure: about 1.6 times, with a range that nearly reaches 1.

Scripts: `journal_rates_fetch.py` -> `journal_rates.py`; `journal_rates_wording.py` checks the comparison group.
Full numbers: `journal_rates_results.json`.

## Method

- One rule on both sides: the paper is in PubMed Central's open-access set, dated 2021-2026, and has a spreadsheet
  (xlsx, xls, csv, tsv) attached. 330 of the 500 flagged papers qualify. Left out: 20 not in PMC, 24 not open access
  or outside those years, 126 without a spreadsheet (many of these have zip files).
- Papers that could be flagged = articles in the journal and year x the share of a random 200 with a spreadsheet
  (3,000 a year for all of PMC).
- Ratio = flagged papers / number expected at the comparison group's rate in the same years. Ranges are 95% and
  cover chance in both the flagged counts and the samples, not the limits below.

## Nature Communications against others

| Compared with | Ratio (95% range) | Flagged / could be flagged |
|---|---|---|
| Rest of PMC | 5.8 (4.6-7.3) | 134 / 33,604 vs 196 / 311,602 |
| Rest of PMC, same spreadsheet size | 7.0 (5.0-9.2) | |
| Rest of PMC, zip files counted too | 10.0 (8.1-12.3) | 159 / 39,404 vs 242 / 673,632 |
| **Four journals that ask for figure data, pooled** | **1.6 (1.1-2.5)** | 134 / 33,604 vs 30 / 12,124 |

The four are Nature, Communications Biology, Journal of Clinical Investigation and JCI Insight. In a sample of 40
spreadsheet papers each, "source data" or "supporting data values" appears in 39, 26, 40 and 40 (Nature
Communications: 37), against 1 for PLOS One, 0 for Scientific Reports and 1 for PeerJ.

An earlier run with a different random sample gave 5.3 (4.0-6.8) against the rest of PMC.

## By journal (5 or more qualifying flagged papers)

| Journal | Flagged | Per 1,000 | Ratio to rest of PMC |
|---|---|---|---|
| Nature Communications | 134 | 4.0 | 5.8 (4.6-7.4) |
| PLOS One | 30 | 1.3 | 1.7 (1.0-2.4) |
| PeerJ | 16 | 2.2 | 2.8 (1.5-4.4) |
| Communications Biology | 13 | 2.0 | 2.3 (1.1-3.7) |
| Frontiers in Medicine | 8 | 7.2 | 6.7 (2.2-13.4) |
| Frontiers in Psychology | 7 | 5.7 | 6.7 (1.9-13.3) |
| Frontiers in Public Health | 6 | 3.7 | 2.7 (0.8-5.5) |
| Journal of Clinical Investigation | 6 | 3.6 | 3.0 (0.9-5.8) |
| Nature | 6 | 3.0 | 2.8 (0.9-5.4) |
| Scientific Reports | 6 | 0.4 | 0.5 (0.1-1.0) |
| JCI Insight | 5 | 2.5 | 2.2 (0.4-4.4) |
| eLife | 5 | 1.0 | 1.5 (0.3-3.0) |

Do not read this as a ranking. The smaller journals are listed because they reached 5 flagged papers, which by
itself picks out high rates. One author group (see `bibliography_results.md`) has 3 of the 8 in Frontiers in Medicine
and 2 of the 6 in Frontiers in Public Health; it has none in Nature Communications.

## Limits

- **Which papers Blacklight scanned is not published by journal.** A journal scanned more completely looks higher here.
- The comparison with journals that ask for figure data was added after the first result was seen. Its journals were
  also picked from those with 5 or more flagged papers, which makes their rate look higher and the gap smaller.
- This says nothing about editors, reviewers or intent. A flagged paper is a match, not a finding of misconduct.
