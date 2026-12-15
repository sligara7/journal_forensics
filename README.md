# journal_forensics

Finds published data that matches the output of a seeded random-number generator (for example
NumPy with seed 42), or that is a copy of other data in the same file.

**Findings report matches, not misconduct.** Each one says what matched and how unlikely the match is
by chance. A match can be an unreplaced placeholder or a simulation the paper did not describe; nothing
here makes a claim about intent or about a person.

## Results so far (2026-12-15)

| Data | Result |
|---|---|
| Hoijman et al., Nature 2021, Fig. 2h (found by Blacklight) | Found blind: all 78 values fit MATLAB `randn`, seed 0, draws 1158 to 1235, scaled by 30 |
| PLOS One 2026, Zenodo 17702665 (found by Blacklight) | 20 of 21 measurement columns fit NumPy `randn`, seed 42, in consecutive blocks of 15 draws from one run. The remaining one, column S, is close (r = 0.9965) but does not fit within rounding, so it is not counted |
| Watson et al., Nature 2021, Extended Data Fig. 1c (found by Bunsen) | The same 7 pairs of identical wells, 140 identical readings |
| Three more papers on Blacklight's list | Missed; see *Known gap* |

Citations and repeat lead authors across Blacklight's 500 papers:
[results/bibliography_results.md](results/bibliography_results.md). Authors appear as OpenAlex IDs.

## Where things live

| What | Where |
|---|---|
| Requirements, decisions, test records, known defects | flo2 design "RNG data forensics" (`1a7f436a1459beba`): the source of truth for *why* |
| Code | `rngforensics/` (its [README](rngforensics/README.md) says how to run each script) |
| Results | `results/` |
| Papers' source data, Blacklight's paper list | `data/`, local only, see [data/README.md](data/README.md) |
| Blacklight's MATLAB script | `blacklight_code/`, local only, see [blacklight_code/README.md](blacklight_code/README.md) |

Code and results were imported from the design's files on 2026-12-15.

## Setup

Python 3.10+ with `numpy`, `scipy` and `openpyxl`.

```
python3 rngforensics/test_seedlib.py                      # generators against known R and MATLAB values
python3 rngforensics/seedlib.py seedlib.npz               # build the seed library (160 MB)
python3 -I rngforensics/run_workbook.py <file.xlsx> seedlib.npz out.json
```

## Credit

- **Blacklight** found the seeded-data papers this work starts from, and wrote the MATLAB `randn` port it uses:
  [Hundreds of papers report randomly generated numbers as data](https://blacklight.science/posts/papers-report-rng-data/) (2026-12-10).
- **Bunsen** found the duplicated wells in Watson et al.
- Citation data: OpenAlex and Semantic Scholar.

## Known gap

The matcher misses three papers that Blacklight reports as MATLAB-generated. Two causes are measured:
values drawn later in the stream than the library's 2,000 draws, and columns with mixed precision or an
edited value. The third paper is not diagnosed. See `fact:matcher-misses-matlab-cases-2026-12-15` in the design.

## License

Copyright 2026 Anthony Sligar. The code and documents in this repository are under the
[Apache License 2.0](LICENSE). It does not cover Blacklight's `repro.py` or the papers' source data, which
are not included here and belong to their authors.
