# PERF 02 column metadata results

Column inspection now computes one null mask per feature and reuses its non-null
values, type decision, and categorical cardinality. Numeric and datetime constant
checks compare values instead of sorting unique values; a bounded prefix avoids
scanning ordinary varying columns twice. Scaling checks reuse already filtered values.
Encoding selection accepts the cached category count.

Existing classifications remain unchanged, including nullable dtype behavior and
text detection using the non-null row count. Target inspection is unchanged.

## Comparison method

The paired runs use the working tree with PERF 01 already applied as their before
version. This isolates PERF 02 from the original baseline's different store lifecycle
and app-metadata behavior. Both runtime source snapshots are archived beside the
results, with per-case source hashes, environment details, logs, and RAM samples.

Three separate workers per version run the identical seeded 10,000 × 1,000 regression
case with Baseline. One worker per version confirms the result at 500,000 × 1,000.
These sizes include the external 20% holdout: AutoML receives 8,000 and 400,000 rows.
Both versions use two threads, a 300-second training budget, and a 600-second external
timeout. Runs are sequential on the same shared host, with lightweight stage logging
and 100 ms resource sampling enabled on both sides; cProfile is disabled.

Reproduce using [small configuration](configs/perf02.json) and
[large configuration](configs/perf02-large.json), with a new output directory for each
version. The saved manifests retain the exact four-case sequence used here.

## Measured results

| Measurement | Before | After |
|---|---:|---:|
| 10k × 1,000 metadata median | 1.652 s | 0.413 s |
| Metadata range, three runs | 1.615–1.667 s | 0.412–0.415 s |
| 10k × 1,000 fit median | 4.345 s | 3.045 s |
| Fit range, three runs | 4.320–4.432 s | 3.029–3.048 s |
| Small-case peak worker RSS median | 526.36 MiB | 526.10 MiB |
| Small-case peak worker RSS range | 523.24–526.62 MiB | 524.59–527.05 MiB |
| 500k × 1,000 metadata | 64.087 s | 25.343 s |
| 500k × 1,000 fit | 177.023 s | 137.193 s |
| Large-case peak worker RSS | 10,258.59 MiB | 10,257.77 MiB |

Column inspection uses 75% less time on the small cases and 60% less on the large
confirmation. Full fit time falls 30% and 22.5%, respectively. Small timing ranges do
not overlap. Peak RAM is effectively unchanged: small-run ranges overlap and the
large peak differs by less than 1 MiB. These are three small repetitions and one large
confirmation on a shared host, not a general performance guarantee. Kernel worker
high-water RSS is used here because 100 ms sampling can miss short allocation peaks;
both measurements are preserved in the comparison JSON.

All eight paired fits completed the same model without exhausting their budgets.
Their saved metadata is exactly equal, validation prediction files are byte-identical,
and holdout RMSE is exactly equal (4.427532958692826 small; 3.1767548136330213 large).
Every run passed prediction and reload checks. Three Decision Tree smoke cases also
passed with the same regression RMSE and binary/multiclass logloss as PERF 01.

**Remaining bottleneck:** `_save_data` self time is 99.54 s before and 98.63 s after
on the large case. This includes app-schema statistics introduced by PERF 01 to
preserve app behavior after store cleanup. It warrants a separate optimization;
PERF 02 does not resolve that runtime tradeoff. Validation copies still set the
approximately 10 GiB peak, as tracked by PERF 04.

## Validation

The metadata equivalence suite passes 58 cases against a frozen copy of the previous
implementation. It covers numeric, nullable, boolean, categorical, datetime/timezone,
text, constant, all-missing, infinity, text/cardinality thresholds, scaling boundaries,
and strided numeric arrays. Existing exceptions are preserved where relevant.

The broader run passed 130 tests across metadata, preprocessing, tuner, and training
store lifecycle checks. Four subsequently added strided-array cases also passed,
bringing distinct covered tests to 134. Logs are saved with the after artifacts.
All 3,373 frozen original-baseline checksums were verified unchanged.

## Saved evidence

- [Before report](../../performance-results/perf02-before/report.md)
- [After report](../../performance-results/perf02-after/report.md)
- [Regression, binary, and multiclass smoke report](../../performance-results/perf02-smoke/report.md)
- [Machine-readable comparison](../../performance-results/perf02-comparison.json)

Results and source archives are local and Git-ignored. Generated input matrices are
recreated from the saved generator, seed, and configuration, rather than archived.
