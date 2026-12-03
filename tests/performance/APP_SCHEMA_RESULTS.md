# App schema performance results

The app-schema optimization restores the original 90-second training budget on the
500,000 × 1,000 regression Baseline case. Three fits complete in 47.511–47.726 seconds,
with median 47.68 seconds versus the frozen baseline's 74.31 seconds, about
35.8% less time. Predictions and quality are preserved for matched workloads,
and store cleanup remains intact.

## Implementation

[App metadata](../../supervised/apps/metadata.py) reuses cleaned columns for type
inference and numeric statistics. Strided columns are copied one at a time into
contiguous memory. Prefix uniqueness checks avoid full-column hashing once they
prove that a feature cannot be boolean or that its histogram uses ten bins. Numeric
type detection can reject integer classification from a small prefix, preserving
the existing full check when needed.

Defaults, exact medians, histogram edges/counts, category ordering, nullable behavior,
and infinity fallbacks retain their previous semantics. There is no sampling or
wide-feature omission. Schema generation remains after imbalance resampling and
inside fit; only the compact schema survives cleanup. The owned-store lifecycle is
unchanged.

## Schema comparisons

Three alternating before/after pairs use the frozen pre-optimization schema builder
and identical C-order float64 data. Times below exclude profiling. All six schema
pairs match exactly. Rows here are actual schema input rows; the large fit benchmark
has 500,000 total generated rows, with 400,000 passed to AutoML and 100,000 held out.

| Schema input | Before median and range, s | After median and range, s | Reduction |
|---|---:|---:|---:|
| 10,000 × 1,000 | 1.983 (1.969–1.989) | 1.144 (1.131–1.159) | 42.3% |
| 400,000 × 1,000 | 52.702 (52.647–53.710) | 16.659 (16.488–16.672) | 68.4% |

The sequential small probe replaces preliminary small timings that overlapped test
execution. Large probes ran after those tests finished. Diagnostic profiles are
saved separately. The proposed under-10-second schema target was not reached;
full-fit original-budget completion and preserved outputs were achieved.

## Original budget replay

All 62 frozen cases were replayed with their saved budgets, seeds, task/algorithm
settings, and logging configuration. The corrected original NN suite retains its
actual `n_jobs=-1`; algorithm coverage uses the original explicit limits. Two extra
large repetitions and one ten-fit lifecycle case bring the fit benchmark total to
65 cases. The 360-case algorithm and 60-case mode scaling matrices are not included.

| Status | Original baseline | After schema optimization |
|---|---:|---:|
| error | 3 | 0 |
| partial | 7 | 7 |
| success | 49 | 52 |
| timeout | 3 | 3 |

All 30 explicit algorithm cases pass. Compare the scaling cases individually:

| Case | Original fit | Current fit | Sampled peak RSS | Matched quality |
|---|---:|---:|---:|---|
| 500,000 × 1,000, Baseline | 74.31 s | 47.68 s | 9.998 → 8.599 GiB | exact |
| 10,000 × 1,000, LightGBM | 40.91 s | 42.99 s | 0.711 → 0.711 GiB | exact |
| 100,000 × 100, Decision Tree | 4.71 s | 4.90 s | 0.503 → 0.479 GiB | exact |

Only the first large repetition appears in this table. Across all three repetitions,
large-case sampled peak RSS is 8.527–8.782 GiB and kernel high-water RSS is
8.825–8.828 GiB. The earlier completed pre-schema-fix run recorded
8.825 GiB kernel high-water RSS, so this change shows no material peak-memory regression.
The original frozen baseline has only sampled RSS; it cannot establish an exact
kernel-peak comparison. The smaller scaling cases remain slightly slower than the
original single observations; this is not a universal training speedup.

Large-case median column metadata time is 24.64 seconds, validation splitting
0.77 seconds, and the rest of `_save_data`, primarily app-schema work,
19.19 seconds. Before this fix, that last component was about 100 seconds,
and the case produced no model under the 90-second budget. Its separately completed
300-second-budget fit took 130.75 seconds. No budget was increased in this replay.

## Correctness and cleanup

All 45 comparable completed non-profile cases retain recorded RMSE/log loss within
rtol=1e-10 / atol=1e-12; 44 match exactly. The regression Random Forest RMSE
differs by 2.22e-16 in the recorded runs.
A separate reload audit covers 54 completed-fit pairs, including repeated-fit cycles
and repaired NN cases compared with the corrected NN baseline. All recomputed accuracy
and quality metrics match exactly; 48 prediction arrays are bit-identical and all 54
are within rtol=1e-10 / atol=1e-12. Maximum absolute difference is 1.33e-15.

Saved schemas match the pre-optimization replay in all 68 available comparisons.
The frozen-reference unit suite covers numeric, float32, nullable, categorical,
boolean, datetime, text, constant, missing, infinity, late distinct values, and
strided inputs. A fit/reload test verifies statistics after imbalance resampling.
Together with app, lifecycle, store, validation-isolation, and harness tests,
224 distinct focused checks pass. Input immutability, exceptions, partial training,
resume, stacking, and two live instances remain covered.

Ten independent 20k × 100 regression fits use new seeded datasets and result paths.
Store entry counts and logical retained bytes are zero after every cleanup. Cleanup
RSS ranges from 342.91 to 359.37 MiB; the final value is 359.37 MiB.
RSS includes the current input and allocator/native caches, so it is not a measure
of retained store references. Lifecycle tests also assert release while AutoML
objects remain live, before garbage collection.

## Mode outcomes

These short-budget modes may train/select different candidates as available time
changes, and NN is now eligible with explicit thread limits. They are not matched
fixed-work accuracy comparisons. Scores below are RMSE for regression and log loss
for classification; lower is better. Partial results and external timeouts remain
visible rather than being counted as successful full runs.

| Task and mode | Status before → after | Score before → after |
|---|---|---:|
| regression / Explain | success → success | 0.492473 → 0.497462 |
| regression / Perform | partial → partial | 0.484951 → 0.484951 |
| regression / Compete | partial → partial | 0.491740 → 0.491740 |
| regression / Optuna | timeout → timeout | — → — |
| binary_classification / Explain | partial → partial | 0.147274 → 0.147274 |
| binary_classification / Perform | partial → partial | 0.145492 → 0.145492 |
| binary_classification / Compete | partial → partial | 0.143948 → 0.143948 |
| binary_classification / Optuna | timeout → timeout | — → — |
| multiclass_classification / Explain | success → success | 1.356320 → 1.291490 |
| multiclass_classification / Perform | partial → partial | 1.250641 → 1.250641 |
| multiclass_classification / Compete | partial → partial | 1.258092 → 1.259652 |
| multiclass_classification / Optuna | timeout → timeout | — → — |

## Saved evidence and reproduction

All 3,373 original baseline files pass their frozen checksums. New artifacts are
under [app-schema-2026-10-08](../../performance-results/app-schema-2026-10-08/).
They include configuration snapshots, source archives, dependency versions, stage
spans, resource samples, logs, models, schema equality checks, and prediction audits.
Raw feature matrices are regenerated from the saved deterministic NumPy recipe and
seeds; they are not stored. Artifacts remain local and gitignored, not remote backups.

- [Per-case JSON](../../performance-results/app-schema-2026-10-08/replay/comparison.json)
- [Per-case CSV](../../performance-results/app-schema-2026-10-08/replay/comparison.csv)
- [Prediction audit](../../performance-results/app-schema-2026-10-08/replay/prediction-audit.json)
- [Saved-schema audit](../../performance-results/app-schema-2026-10-08/saved-schema-audit.json)
- [Ten-fit report](../../performance-results/app-schema-2026-10-08/replay/cleanup-ten-fits/report.md)
- [Sequential small schema probe](../../performance-results/app-schema-2026-10-08/small-sequential/comparison.json)
- [Large schema probe](../../performance-results/app-schema-2026-10-08/schema-comparison.json)

Run the opt-in schema probe with `python -m tests.performance.app_schema_probe
--output /new/path --rows 10000 400000 --features 1000 --repeats 3` on an otherwise
idle host. For full-fit replays, use the saved `case.json` settings and a fresh output
directory; do not overwrite the frozen baseline. Measurements are from a shared
host and are not production performance guarantees.
