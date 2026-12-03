# PERF 04 validation copy reduction

Validators select rows directly from the owned training store. They no longer retrieve
a deep copy of the full feature matrix before allocating the train and validation
subsets. Full-data `Store.get` and `load_data` calls retain their previous copy behavior.

`Store.get_rows` accepts one-dimensional array selectors. It rejects slices, which can
expose writable views on older pandas. Fancy row selection creates independent data
or uses pandas copy-on-write; callers receive an independently mutable DataFrame, not
a borrowed store reference. As with existing pandas deep copies, this does not recursively
clone mutable Python objects inside object cells.

Split validation applies sklearn's unchanged split options to row positions, then
loads aligned subsets for features, target, sample weights, and sensitive features.
Input-length checks and saved original index labels are preserved. K-fold setup uses
the target to generate folds and checks feature length without loading the feature
matrix. Existing k-fold label selection and custom-validation positional selection
remain unchanged. All three validators use the same subset-loading helper.

## Copy accounting

With 500,000 total rows × 1,000 float64 features, the generator retains approximately
3.73 GiB of feature data. AutoML receives 400,000 rows, reserving the other 100,000 for
an external holdout. The redundant deep copy of those training features occupies
3.2 billion bytes, or 2.98 GiB. Previously that copy overlapped the source and selected
train/validation frames. Selecting directly from the store removes this overlap.
Preprocessing receives isolated subsets and may mutate them without changing stored
inputs or later folds/models. No preprocessing mutation rules were relaxed. The remaining end-to-end peak appears
inside `Preprocessing.fit_and_transform`. Numeric clipping there builds intermediates
and is a candidate for a separate allocation investigation; it was not changed here.

## Measurement method

The before runtime is the working tree with PERF 01 and PERF 02 already applied.
Before/after workers alternate on the same host, with identical generators, seeds,
two-thread limits, stage instrumentation, debug logging, and 100 ms RAM sampling.
No cProfile or simultaneous benchmark workers are used.

Three repetitions per version isolate split validation on the 500k × 1,000 dataset.
The probe hashes every selected feature value, target, and index outside the timed
split. Consequently its overall worker wall time includes correctness-hashing costs
and is not a training-time comparison. Additional 20k × 1,000 probes cover k-fold
setup/splitting and custom validation. Two complete 500k × 1,000 Baseline fits on each
version check the effect inside AutoML, including prediction and reload.

Use [validation configuration](configs/perf04-validation.json) for the three large
probes and [full-fit configuration](configs/perf04-large.json) for confirmation. Exact
configurations for all seven paired cases are saved in the run manifests. Runtime
source archives, per-file hashes, dependency versions, host conditions, logs, and RAM
samples accompany the results. Peak figures use kernel worker high-water RSS because
short allocation peaks can be missed by polling; sampled process-tree peaks are also
preserved.

## Repeated validation measurements

| Measurement | Before | After |
|---|---:|---:|
| 500k × 1,000 peak RSS median | 10.016 GiB | 7.035 GiB |
| Peak RSS range, three workers | 10.016–10.018 GiB | 7.034–7.036 GiB |
| Split time median | 10.473 s | 0.774 s |
| Split time range | 10.352–10.525 s | 0.760–0.780 s |
| 20k × 1,000 k-fold peak RSS | 0.693 GiB | 0.572 GiB |
| K-fold split time | 0.120 s | 0.033 s |
| K-fold setup time | 0.203 s | 0.128 s |
| 20k × 1,000 custom peak RSS | 0.692 GiB | 0.574 GiB |
| Custom split time | 0.118 s | 0.030 s |

The large validation peak falls by 2.98 GiB (about 30%), and median split time falls
by about 93%. Before/after ranges do not overlap across the three repeated cases.
K-fold and custom numbers are single supplementary cases, not repeated estimates.
All five probe pairs have exactly matching hashes of every selected feature value,
row index, and target. Native allocation profiling was unnecessary: the measured RAM
reduction agrees with the size of the removed full-frame copy.

## Complete AutoML confirmation

Two full fits per version completed the same Baseline model without budget limits.

| Measurement | Before | After |
|---|---:|---:|
| Overall peak worker RSS median | 10.018 GiB | 8.826 GiB |
| Overall peak RSS range | 10.0176–10.0185 GiB | 8.82610–8.82614 GiB |
| Fit time median | 139.352 s | 129.292 s |
| Fit time range | 138.356–140.348 s | 129.269–129.316 s |
| Split time median | 10.653 s | 0.791 s |
| Split time range | 10.433–10.873 s | 0.771–0.811 s |
| External holdout RMSE, both repetitions | 3.1767548136330213 | Exactly equal |

Overall peak RAM falls about 12% and median fit time about 7%. The end-to-end RAM
saving is smaller than the validation-only saving because the largest remaining
allocation occurs during preprocessing. Polling observed this peak within
`Preprocessing.fit_and_transform`; its short-lived allocations are why kernel
high-water RSS, rather than just the sampled peak, is reported here.

Saved metadata is exactly equal, and split-index files and validation-prediction CSVs
are byte-identical in both full-fit pairs. Predictions and reloads pass; each completed
fit retains zero store entries. Regression, binary, and multiclass Decision Tree smoke
runs also pass with exactly the same holdout scores as PERF 02.

The repeated ranges support this improvement on the tested workload. Two complete
fits and three isolated validation repetitions on a shared host do not establish a
universal runtime/RAM guarantee. App-schema generation still dominates elapsed time
and was not changed. All 3,373 frozen original-baseline checksums remain unchanged.

## Correctness and compatibility

- 141 library tests passed across validators, store operations, training lifecycle,
  resume/stacking, and preprocessing; nine benchmark harness tests also passed.
- The 66 validation/store tests passed again on pandas 2.2.3, with copy-on-write
  disabled by default. The primary environment uses pandas 3.0.3.
- Tests cover shuffle/stratification/seeds, repeated folds, saved indices, nonstandard
  indices, missing features/targets, optional weights and sensitive features,
  checkpoint-backed selection, overlapping/duplicate/boolean custom indices, and
  mutation of returned feature/target/weight/sensitive data.
- Actual missing-value filling, categorical encoding, scaling, and column removal
  leave subsequent consumers unchanged. Full-feature reads are forbidden in a focused
  validation test to guard against restoring the redundant copy.
- Linear and Decision Tree models trained together using split, repeated k-fold, and
  custom validation produce exactly the same predictions as a full-copy reference.
  Input immutability and reload predictions are checked.

## Saved evidence

- [Before report](../../performance-results/perf04-before/report.md)
- [After report](../../performance-results/perf04-after/report.md)
- [Three-task smoke report](../../performance-results/perf04-smoke/report.md)
- [Machine-readable comparison](../../performance-results/perf04-comparison.json)

Artifacts are local and Git-ignored. Source and generator snapshots are archived;
input matrices are regenerated from their saved configuration and seed.
