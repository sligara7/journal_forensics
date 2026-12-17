# Blind benchmark, run 1 (2026-12-17)

30 workbooks, 625 columns: real measured columns from public UCI and USGS datasets mixed with generated ones at
five levels (see `rngforensics/benchmark.py`). Built with `benchmark.py build <real> benchmark_ai_scripts bench1
--books 30 --seed 1`; `key.json` is the answer key (which column is what). The workbooks and the real data are
not kept here; the same build command on the same downloads makes them again.

Screened in full mode with the code of commit 3e0eead (before fast mode, the starting-window search and the
copy-check changes of 2026-12-17), seed library 0-999 plus the long streams for 0, 1, 42, 123, 1234, 12345.
`scores.md` is the summary, `scores.csv` one row per column, `scores.json` both.

What it shows:

- Every column from a searched seed was found (41 of 41 testable), and all log-transformed (15) and sorted (12)
  ones. Edited columns: 4 of 12.
- No generator match on any of the 301 testable real columns.
- Nothing from seeds outside the search (2020, 2023, 2024, 31415: 0 of 32) or from the AI scripts' seeds
  (1101-5505), as expected for that version; the starting-window search added later covers seeds below 1,000,000.
- 7 questions about copies touch real columns only; not yet checked whether those are true repeats in the public
  data (the Beijing stations, for one, share weather readings).

Not yet run: the same books with the current code, in full and in fast mode with the starting-window search.
