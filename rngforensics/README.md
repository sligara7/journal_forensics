# RNG data forensics: seed library, matcher, self-match, sorted-data match

Finds published data columns that are an affine image (a + b*x, then rounded)
of a seeded random-number stream, or of another series in the same dataset.

## Files

| File | What it does |
|---|---|
| `seedlib.py` | Raw output, seeds 0-999 x 2,000 values, for NumPy `RandomState` randn/rand, NumPy `default_rng` standard_normal/random, Python `random` gauss/random, R `set.seed` + rnorm/runif, MATLAB `rand`, and MATLAB `randn` when Blacklight's script is present (see `matlab_randn_loader.py`). |
| `matlab_randn_loader.py` | Loads MATLAB `randn` from Blacklight's `repro.py` at run time; that script is not included here. |
| `matcher.py` | Stage 1: correlation against every window (strides 1-4), long streams for common seeds, and short chunks so an edited value cannot hide a match. Stage 2: the largest set of values that fit within half their own rounding step, at least 8 and at least half the column. Flags at match strength >= 6 (-log10 false-match probability, all windows searched counted in). |
| `sortmatch.py` | The same for data that was sorted or shuffled: the sorted column must fit a sorted stream window exactly. Reports columns too short or too coarse as not testable. |
| `selfmatch.py` | Same two stages with the dataset's other columns as the reference: exact, scaled/offset, partial and shifted copies, and blocks of 10 or more rows repeated within one column. Excludes constant and index-like (time) columns, and values that recur all through a column (dose lists). Each column's rounding is the coarsest grid its values sit on (averages of 3 or 9 readings print long decimals), or the instrument's own step when every value sits on one lattice coarser than the printed digits (a balance resolving 1/96 of a percent). Chance estimate uses how closely different series in the table already fit each other, or how much the stretch itself moves (smooth curves allowed for), whichever is less. |
| `ordinal.py` | Rank-order index for fast mode: every 11-value window of every stream, stored by the order of its values (unchanged by scaling and shifting) and looked up by binary search. Orders that rounding could change are each looked up. |
| `startmatch.py` | Starting-window search: the first 16 values (strides 1-4) of seeds 0-999,999 and the common larger seeds in `seeds_common.json`; the screen then searches a found seed's whole stream for the sheet's other columns. About 4 GB; build once (`startmatch.py build`, about 25 minutes on 4 cores). |
| `seeds_common.json` | Common seeds above 999,999: those seen twice or more in 5,425 seed calls sampled from GitHub code search (2026-12-17), and every date 2000-2026 written as YYYYMMDD. |
| `benchmark.py` | The blind benchmark: builds workbooks mixing real measured columns with generated ones at five levels of difficulty, keeps the answer key apart, screens them and scores the reports per level. |
| `benchmark_ai_scripts/` | The 15 data-making scripts three AI models wrote for the benchmark's AI level when asked for realistic example data. |
| `corpus_fetch.py` | Fetches the spreadsheet supplements of a sample of open-access papers (Europe PMC search; Springer Nature's file server), spread over random publication dates. The data stays with whoever runs it. |
| `corpus_screen.py` | Screens every fetched spreadsheet in fast mode, each file in a child process with a time limit, two or more at once; with `--full-after`, a full screen of files where fast mode found anything. Writes one report per file and `summary.csv`. |
| `test_fast.py` | Fast mode against the full search on 80 planted columns (all generators, strides, negative scales, coarse rounding, an edited value), and 300 unrelated columns. |
| `test_startmatch.py` | The starting-window search: planted columns from seeds outside 0-999 found, unrelated ones not; and through the screen, a sheet of columns from one seed found and asked about once. |
| `test_selfmatch_selfjoin.py` | Copies within one column: planted blocks found; dose lists, clock hours, sine waves, decay curves, counts and, given the folder, 1,185 blocks of real public sensor and lab data not flagged. |
| `test_seedlib.py` | Checks the R and MATLAB streams against values printed by R and MATLAB. |
| `test_matcher_fixes.py` | Mixed precision, deep streams and edited values, with a real column. Needs `seedlib.npz` in this folder. |
| `test_matcher_calibration.py` | Pins the matcher's chance estimate: unrelated columns of real shapes against fresh random numbers. Takes another `matcher.py` as argument. |
| `test_sortmatch.py` | The same for `sortmatch.py`, plus planted sorted and shuffled columns. |
| `regression_v2.py` | Unrelated and planted columns through the full search: false matches and detection. |
| `planted_test.py` | Plants seeded columns among unrelated ones; measures detection and false matches. |
| `screen.py` | All checks on one spreadsheet, with a report for a journal editor. Build `seedlib.npz` first; about 3 GB of memory, 10 to 60 seconds per column. |
| `test_screen.py` | The screen on made-up workbooks with known answers, and the wording of its report. |
| `test_selfmatch_stretches.py` | Pins the copy check on track numbers, counters and smooth columns: no false copies, planted ones found. |
| `planted_dup_test.py` | Synthetic Seahorse-style tables with planted copies vs clean tables. |
| `test_selfmatch_calibration.py` | Pins the chance-estimate fix: fails on the original formula (`--old`), passes on the current one. |
| `rc_check.py` | The root-cause check that reproduced the self-match false matches. |
| `summarize.py` | Prints a summary of a planted_test results CSV. |
| `run_workbook.py` | Runs the RNG matcher over every numeric column of an Excel file (raw, log and fractional-part forms). |
| `run_hoijman.py`, `run_watson.py`, `watson_summary.py` | Runs on the two Nature 2021 Source Data files listed in `../data/README.md`. |
| `rc_long_stream.py` | Searches a long MATLAB seed-0 stream, past the library's 2,000 draws. |
| `inspect_xlsx.py` | Prints the first rows of each sheet of an Excel file. |
| `openalex_fetch.py`, `repeat_authors.py`, `citations.py` | Look up flagged papers in OpenAlex: repeat lead authors against chance, and citation counts. |
| `journal_rates_fetch.py`, `journal_rates.py`, `journal_rates_wording.py` | Flagged papers per journal against papers that could be flagged. |
| `reliance_fetch.py`, `reliance_labels.py` | Citing sentences from Semantic Scholar, and the hand labels for how citing papers use the flagged ones. |

Needs Python 3.10+, numpy, scipy, and openpyxl for the Excel scripts. The RNG matcher with its long
streams needs about 3 GB RAM per process, and takes about 9 s per column. Self-match: ~0.5 s per 33-column table.

## Run

```
python3 seedlib.py seedlib.npz          # build the cache (~10 s, ~160 MB)
python3 test_seedlib.py                 # R and MATLAB reference check
python3 planted_test.py seedlib.npz 240 240 planted_results.csv
python3 planted_test.py seedlib.npz 80 80 planted_results_R.csv R. 20261216
python3 summarize.py planted_results.csv
python3 planted_dup_test.py 40 100      # writes planted_dup_results.csv
python3 test_selfmatch_calibration.py   # must exit 0
python3 -I test_matcher_calibration.py  # must print ALL PASS
python3 -I test_matcher_fixes.py        # must print ALL PASS
python3 -I test_sortmatch.py            # must print ALL PASS
python3 -I regression_v2.py seedlib.npz 300 150 regression_v2.json   # must show 0 false matches; over an hour
python3 -I sortmatch.py <file.xlsx> seedlib.npz sorted.json
python3 -I test_screen.py               # must print ALL PASS
python3 -I test_selfmatch_stretches.py  # must print ALL PASS
python3 -I screen.py <file.xlsx> seedlib.npz report.html [--declared declared.csv] [--sheets "A,B"]
python3 -I test_fast.py                 # must print ALL PASS
python3 -I test_startmatch.py           # must print ALL PASS
python3 -I test_selfmatch_selfjoin.py [real-data folder]   # must print ALL PASS
python3 -I startmatch.py build start1m  # once: seeds 0-999,999 and the common seeds; about 4 GB
python3 -I screen.py <file.xlsx> seedlib.npz report.html --fast --start start1m   # fast mode, for sorting many files
python3 -I benchmark.py build <real-data folder> benchmark_ai_scripts bench   # then: screen, score (see benchmark.py)
```

Matching one column against the seed library:

```python
import seedlib, matcher
names, data = seedlib.load("seedlib.npz"); idx = matcher.Index(data)
m = matcher.match(values, step=0.01, names=names, data=data, index=idx)
```

Copies within one table (rows x columns, NaN for empty; rounding step per column):

```python
import selfmatch
copies = [c for c in selfmatch.find_copies(table, steps) if c.flagged]
```

## Results, 2026-12-15

**Rebuilt matcher** (`regression_v2.py`, 10 streams): 0 of 300 unrelated columns flagged. Planted: 45/50 plain,
36/50 with one value in ten edited, 45/50 deep in a long stream, all at the right seed and draw.

**RNG run 1** (original matcher; 6 NumPy/Python streams; 240 planted, 240 unrelated): 0 false matches;
168/240 flagged, all with the exact stream, seed, offset and stride.
Flagged by column length: n=6 9/42, 8 12/31, 10 30/43, 15 39/42, 25 38/41, 50 40/41.
Max unrelated strength 0; min flagged strength 6.08.

**RNG run 2** (R streams planted, full 8-stream library; 80 planted, 80 unrelated):
0 false matches; 58/80 flagged, all exact source.
n=6 2/13, 8 8/14, 10 14/17, 15 10/12, 25 8/8, 50 16/16.

**Self-match** (200 tables with one planted copy, 100 clean; noise 0.05/0.3/1.0,
rounding 1/2/6 decimals): 0 false matches in 300 tables. Detected: exact 36/40,
scaled 36/40 (37/40 before the 2026-12-16 fix below), offset 36/40, partial 15/40, shifted 16/40. Whole-well copies are
caught in every cell except where noise is below the rounding step (different
wells then genuinely fit within rounding, so holding back is correct). Short
partial copies are mostly missed at 1-2 decimals: the cost of a cautious estimate.

Misses in all tests are almost all stretches that do fit but are too short or
too coarsely rounded to rule out chance.

Known example: `np.random.seed(42); 3.58 + 0.25*np.random.randn(15)` rounded
to 2 decimals is recovered as seed 42, offset 0, strength 15.5.

## Root cause: self-match false matches (2026-12-15)

The first self-match run flagged 9,218 copies that were never planted. The
original chance estimate treated values as independent, with the stretch's own
spread; wells that share a shape fit each other far more often than that (measured
0.49 vs 0.0084 predicted, over 6 rows at noise 0.05, 1 decimal). Fix: estimate
chance from how closely different series in the same table already fit
(`pair_noise`). Rule: every detector carries a calibration test in which the
predicted chance is at least the measured chance on clean data.

Not established: synthetic data only; `pair_noise` can be fooled if most columns
in a table are copies.

## Root cause: RNG matcher false matches (2026-12-15)

The rebuilt matcher first flagged three columns of the mRNA paper on a multiplier of 1e-21: a flat line through a
repeated value. Two errors in the score: it credited the stream with spread the stream did not explain, and it
charged the two values that fix a and b at the average precision instead of the most precise. Same class as above:
a chance estimate that assumes independent values of like precision. Pinned by `test_matcher_calibration.py`, which
fails on the matcher before the fix and on versions with only one of the two errors corrected.

## Root cause: false copies of short, flat stretches (2026-12-16)

The screen's first run on real papers said a column of track numbers (1, 1, 1, 2, 2 ...) repeated a column of positions,
at 1 in 10^15, and that two lists of bin numbers were copies. The chance estimate used how far apart whole columns of the
sheet sit, though the stretch itself hardly moved or only counted up. A stretch now counts only for the movement in it that
a steady trend does not explain (a median, so one jump is not enough). On made-up tracking, counter and smooth sheets the
version before gave 2,096 false copies and this one 0, both finding 24 of 24 planted copies; on the Seahorse-style tables,
139 of 200 planted copies against 140 before, still 0 false. Pinned by `test_selfmatch_stretches.py`, which fails on the version before.
