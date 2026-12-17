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
| PLOS One 2026, Zenodo 17702665 (found by Blacklight) | All 21 measurement columns match NumPy `randn`, seed 42, in consecutive blocks of 15 draws from one run. In 20 of them every value fits; in column S, 14 of 15 do |
| Watson et al., Nature 2021, Extended Data Fig. 1c (found by Bunsen) | The same 7 pairs of identical wells, 140 identical readings |
| Nature Communications 2022, mRNA nanoparticles, Fig. 2 (found by Blacklight) | Four columns match MATLAB `randn`, seed 0, on a log scale: 141 to 150 of the 150 values tested in each |
| Nature Neuroscience 2014, sleep, Figs. 3c and 4c (found by Blacklight) | Three columns match MATLAB `rand`, seed 0, in part: 20 of 39, 11 of 12 and 23 of 39 values |
| Nature Communications 2021, hyocholic acid, Supplementary Fig. 3 (found by Blacklight) | One column matches MATLAB `randn`, seed 0, in part: 95 of the 150 values tested. Blacklight reports generated values mixed with others there |

Citations and repeat lead authors across Blacklight's 500 papers:
[results/bibliography_results.md](results/bibliography_results.md). Authors appear as OpenAlex IDs.

Flagged papers per journal, against how many papers each journal has that could be flagged:
[results/journal_rates_results.md](results/journal_rates_results.md).

## Screen a spreadsheet

`rngforensics/screen.py` runs every check on one Excel or CSV file and writes a web page for a journal editor:

    python3 -I rngforensics/screen.py submitted.xlsx seedlib.npz report.html --declared declared.csv

Each column gets one result: match found, nothing found, could not be tested (and why), or declared by the authors as
simulated, jittered or a placeholder. Each match comes with a neutral question for the authors and the raw files that
would settle it. [results/screen_sample.html](results/screen_sample.html) is a report on an invented spreadsheet.

On three papers with known answers it found all of them: the 21 PLOS One columns, the Hoijman column and Watson's 7
pairs of wells. It also asks about columns that are alike for good reasons, such as a speed given in two units; the
question says so. How often it is wrong on ordinary submissions has not been measured yet.

## How far to trust a match

- 0 of 300 unrelated columns were flagged, in eight shapes real data takes. By itself that only shows the false-match rate
  is below about 1%; each match carries its own, much smaller, chance estimate, and a calibration test checks those estimates.
- 126 of 150 columns made from a generator were found, all at the right seed and draw. With 15 or more values at 3 or more
  decimals, all 64 were. Nearly all the misses had 8 or 10 values and 1 or 2 decimals, or 10 values with one edited.
- MATLAB `rand` and NumPy's older `rand` give the same numbers for the same seed, so a match to one is a match to both.
- **No match does not mean data is real.** It means no seed and generator in the library fits.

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

## Known gaps

- Seeds 0 to 999 and the first 2,000 draws of each, plus 200,000 draws for seeds 0, 1, 42, 123, 1234 and 12345. A
  generator seeded any other way is not found.
- `sortmatch.py` (sorted or shuffled data) needs the whole column to come from one run, with no value edited.

## License

Copyright 2026 Anthony Sligar. The code and documents in this repository are under the
[Apache License 2.0](LICENSE). It does not cover Blacklight's `repro.py` or the papers' source data, which
are not included here and belong to their authors.
