# RNG data forensics: seed library + matcher + self-match

Finds published data columns that are an affine image (a + b*x, then rounded)
of a seeded random-number stream, or of another series in the same dataset.

## Files

| File | What it does |
|---|---|
| `seedlib.py` | Raw output, seeds 0-999 x 2,000 values, for NumPy `RandomState` randn/rand, NumPy `default_rng` standard_normal/random, Python `random` gauss/random, R `set.seed` + rnorm/runif, MATLAB `rand`, and MATLAB `randn` when Blacklight's script is present (see `matlab_randn_loader.py`). |
| `matlab_randn_loader.py` | Loads MATLAB `randn` from Blacklight's `repro.py` at run time; that script is not included here. |
| `matcher.py` | Stage 1: correlation against every window (strides 1-4). Stage 2: minimax fit, every residual within half the rounding step. Flags at match strength >= 6 (-log10 false-match probability, all windows searched counted in). |
| `selfmatch.py` | Same two stages with the dataset's other columns as the reference: exact, scaled/offset, partial and shifted copies. Excludes constant and index-like (time) columns. Chance estimate uses how closely different series in the table already fit each other. |
| `test_seedlib.py` | Checks the R and MATLAB streams against values printed by R and MATLAB. |
| `planted_test.py` | Plants seeded columns among unrelated ones; measures detection and false matches. |
| `planted_dup_test.py` | Synthetic Seahorse-style tables with planted copies vs clean tables. |
| `test_selfmatch_calibration.py` | Pins the chance-estimate fix: fails on the original formula (`--old`), passes on the current one. |
| `rc_check.py` | The root-cause check that reproduced the self-match false matches. |
| `summarize.py` | Prints a summary of a planted_test results CSV. |
| `run_workbook.py` | Runs the RNG matcher over every numeric column of an Excel file (raw, log and fractional-part forms). |
| `run_hoijman.py`, `run_watson.py`, `watson_summary.py` | Runs on the two Nature 2021 Source Data files listed in `../data/README.md`. |
| `rc_long_stream.py` | Searches a long MATLAB seed-0 stream, past the library's 2,000 draws. |
| `inspect_xlsx.py` | Prints the first rows of each sheet of an Excel file. |
| `openalex_fetch.py`, `repeat_authors.py`, `citations.py` | Look up flagged papers in OpenAlex: repeat lead authors against chance, and citation counts. |
| `reliance_fetch.py`, `reliance_labels.py` | Citing sentences from Semantic Scholar, and the hand labels for how citing papers use the flagged ones. |

Needs Python 3.10+, numpy, scipy, and openpyxl for the Excel scripts. The RNG matcher needs about 1.5 GB RAM per
worker; ~1.4-1.8 s per column on one core. Self-match: ~0.5 s per 33-column table.

## Run

```
python3 seedlib.py seedlib.npz          # build the cache (~10 s, ~160 MB)
python3 test_seedlib.py                 # R and MATLAB reference check
python3 planted_test.py seedlib.npz 240 240 planted_results.csv
python3 planted_test.py seedlib.npz 80 80 planted_results_R.csv R. 20261216
python3 summarize.py planted_results.csv
python3 planted_dup_test.py 40 100      # writes planted_dup_results.csv
python3 test_selfmatch_calibration.py   # must exit 0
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

**RNG run 1** (6 NumPy/Python streams; 240 planted, 240 unrelated): 0 false matches;
168/240 flagged, all with the exact stream, seed, offset and stride.
Flagged by column length: n=6 9/42, 8 12/31, 10 30/43, 15 39/42, 25 38/41, 50 40/41.
Max unrelated strength 0; min flagged strength 6.08.

**RNG run 2** (R streams planted, full 8-stream library; 80 planted, 80 unrelated):
0 false matches; 58/80 flagged, all exact source.
n=6 2/13, 8 8/14, 10 14/17, 15 10/12, 25 8/8, 50 16/16.

**Self-match** (200 tables with one planted copy, 100 clean; noise 0.05/0.3/1.0,
rounding 1/2/6 decimals): 0 false matches in 300 tables. Detected: exact 36/40,
scaled 37/40, offset 36/40, partial 15/40, shifted 16/40. Whole-well copies are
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
in a table are copies; the RNG matcher's negatives were independent random
columns, so the same check has not been run against structured real columns there.
