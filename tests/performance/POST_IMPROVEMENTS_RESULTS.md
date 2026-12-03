# Cumulative performance comparison

This is the replay before the app-schema fix. See [app schema results](APP_SCHEMA_RESULTS.md)
for the subsequent original-budget comparison, which resolves the large-case failure.

This replay compares the current library after PERF 01, PERF 02, PERF 04, and the NN
thread-control fix against the frozen `baseline-2026-10-08-v1`. It covers the 62 cases
originally executed across eight suites, not the unexecuted 360-case algorithm and
60-case mode scaling matrices.

## Outcome

The cumulative result is mixed. Store retention is fixed, NN accepts explicit thread
limits, and matched-workload quality is unchanged. However, eager app-schema statistics
introduced by PERF 01 outweigh the metadata/split gains on the largest dataset. That
case now exhausts its original training budget before producing a model.

| Outcome | Original baseline | Current replay |
|---|---:|---:|
| success | 49 | 51 |
| partial | 7 | 7 |
| timeout | 3 | 3 |
| error | 3 | 1 |

All 62 original cases were attempted. A separate larger-budget completion makes 63
new benchmark runs in total. Algorithm coverage improved from 27/30 to 30/30; the
three originally excluded NN cases now succeed. The new failure is the 500k × 1,000
Baseline case under its original 90-second training budget. Three Optuna cases again
reached their 75-second external deadline. Partial mode results remain partial.

## Quality and predictions

All 44 comparable non-profile cases have exactly matching recorded RMSE/log loss,
including every cycle of the repeated-fit workloads. Common dependency versions match.
The separate reload audit compared 54 completed fits: the 44 cases plus their extra
lifecycle cycles, the larger-budget completion, and repaired NN cases against the
corrected NN baseline. All audited classification accuracies and quality metrics match
exactly. Predictions are bit-identical in 48 pairs; the other six differ by at most
1.78e-15, well inside the stated rtol=1e-10 / atol=1e-12 comparison tolerance.

This does not imply unchanged quality for every AutoML mode: different candidate sets
and budget-dependent model selection produced four changed mode scores, listed below.

## Large-data runtime and RAM

| Case | Baseline fit | Current fit | Sampled peak RSS before → after | Outcome |
|---|---:|---:|---:|---|
| 500,000 × 1,000, Regression, Baseline | 74.31 s | 127.41 s attempt | 9.998 → 4.057 GiB | No model; budget exhausted |
| 10,000 × 1,000, Binary, LightGBM | 40.91 s | 45.01 s | 0.711 → 0.711 GiB | Quality unchanged |
| 100,000 × 100, Multiclass, Decision Tree | 4.71 s | 5.91 s | 0.503 → 0.476 GiB | Quality unchanged |

The failed large attempt never reached training, so its lower 4.057 GiB sampled peak
is not a completed-work memory improvement. Its `_save_data` step took 127.40 s,
including 27.33 s for column metadata and about 100.07 s outside that step, primarily
app-schema statistics. AutoML then logged `Skip simple_algorithms because of the time
limit` and raised `No models produced.` This is an observed configuration-level
regression against the successful original 90-second case.

A separate rerun raised only the training budget to 300 s and external timeout to
600 s. It completed the same Baseline model with exactly the same holdout RMSE
(3.1767548136330213) and matching reloaded predictions:

| Completed large workload | Baseline | Current, larger budget |
|---|---:|---:|
| Full fit | 74.31 s | 130.75 s |
| Column metadata (`_save_data_info`) | 61.26 s | 26.57 s |
| Validation split | 10.05 s | 0.74 s |
| Sampled peak RSS | 9.998 GiB | 8.502 GiB |

The full fit is about 76% slower despite much faster metadata and splitting. The
current kernel high-water RSS is 8.825 GiB; older artifacts lack that measurement, so
the 8.502 GiB sampled peak must not be treated as an exact maximum. The source and
stage measurements identify eager app-schema work as the main net runtime regression.

For the wide LightGBM case, data saving rose from 1.53 to 2.32 s and LightGBM fit rose
from 35.93 to 39.14 s. The latter is an observed single-run difference; this replay
does not isolate its cause from shared-host timing variation. For the large Decision
Tree case, data saving rose from 0.65 to 1.59 s and learner fit from 2.20 to 2.38 s.

## Small repeated timing checks

| Binary Decision Tree, 1k × 20 | Baseline median (range) | Current median (range) |
|---|---:|---:|
| Logging and spans on | 2.943 (2.906–2.981) s | 3.046 (3.000–3.056) s |
| Logging and spans off | 2.904 (2.880–2.925) s | 2.960 (2.960–2.987) s |

These three-repeat groups show small observed increases, not an end-to-end speedup.
Across the 27 matched original-success algorithm-coverage cases, the median paired
fit-time ratio is about 1.008 (roughly +0.8%). Individual cases are single observations;
the per-case CSV retains their actual changes without pooling unrelated workloads.

## Repeated-fit memory

All three stability cases preserve quality across all three regenerated datasets.
Retained store entries changed from `[2, 4, 6]` to `[0, 0, 0]` in every case.

| Three-fit workload | Final cleanup RSS before → after | Total fit time before → after |
|---|---:|---:|
| Binary, 1,000 × 20 | 363.8 → 359.3 MiB | 9.114 → 9.940 s |
| Multiclass, 1,000 × 20 | 435.4 → 431.2 MiB | 31.386 → 33.205 s |
| Regression, 20,000 × 100 | 392.1 → 349.3 MiB | 2.233 → 2.694 s |

RSS is not equivalent to live dataset ownership: native/Python allocators can retain
freed memory. Zero store entries directly confirms that obsolete store references no
longer accumulate; the cleanup RSS figures show the separate resident-memory effect.

## Modes under short budgets

| Task / mode | Status before → after | Holdout metric before → after | Models before → after |
|---|---|---:|---:|
| Regression / Explain | success → success | rmse 0.492473 → 0.497462 | 6 → 7 |
| Regression / Perform | partial → partial | rmse 0.484951 → 0.484951 | 5 → 5 |
| Regression / Compete | partial → partial | rmse 0.491740 → 0.484087 | 12 → 14 |
| Regression / Optuna | timeout → timeout | Unavailable: externally terminated | Incomplete |
| Binary / Explain | partial → partial | logloss 0.147274 → 0.147274 | 5 → 5 |
| Binary / Perform | partial → partial | logloss 0.145492 → 0.145492 | 5 → 4 |
| Binary / Compete | partial → partial | logloss 0.143948 → 0.143948 | 8 → 9 |
| Binary / Optuna | timeout → timeout | Unavailable: externally terminated | Incomplete |
| Multiclass / Explain | success → success | logloss 1.356320 → 1.291490 | 6 → 7 |
| Multiclass / Perform | partial → partial | logloss 1.250641 → 1.250641 | 3 → 3 |
| Multiclass / Compete | partial → partial | logloss 1.258092 → 1.261911 | 14 → 12 |
| Multiclass / Optuna | timeout → timeout | Unavailable: externally terminated | Incomplete |

Lower RMSE/log loss is better. Regression Explain and multiclass Compete worsened
slightly; regression Compete and multiclass Explain improved. The other five completed
or partial mode runs retained their metrics. Model sets and timing-dependent choices
changed, so these are mode outcomes rather than equivalent-work performance estimates.

## Next priority

Optimize app-schema generation while preserving app behavior after store cleanup.
The acceptance check should include the original 500k × 1,000 workload at its original
90-second training budget, in addition to quality, reload, and retained-reference checks.
Do not describe the cumulative changes as a general speed improvement until this
regression is resolved. PERF 05 budget behavior and broader mode controls remain open.

## Method

Every case uses its saved baseline configuration: task, data shape, seed, generator,
algorithm/mode, thread settings, budgets, lifecycle repetitions, instrumentation, and
profiling. The corrected NN suite explicitly preserves its original effective
`n_jobs=-1`; the algorithm-coverage NN cases retain `n_jobs=2` to test the repaired
behavior. Dependencies and completed model lists are checked in the comparison.

The current working tree was copied into an isolated runtime and archived before the
replay. Workers run sequentially. Each run retains source hashes, host conditions,
dependency versions, raw events, logs, resource samples, and model artifacts. Original
baseline files are not regenerated or overwritten.

Ordinary runtime comparisons require successful, non-budget-limited runs with the same
model lists. Profile cases are attribution diagnostics. Mode runs have tight budgets
and can train different models now that NN accepts finite thread limits; they are
reported separately rather than treated as equivalent-work speed measurements.

Fit timing excludes process startup and dataset generation. RAM comparisons use the
sampled process-tree peak available in both versions. Current kernel high-water RSS
is retained separately where available; mixing it with older sampled peaks would
exaggerate apparent differences. Initial baseline cases were generally single runs,
so small timing/RAM changes on the shared host should not be read as proven regressions
or gains. The overhead suite supplies three repetitions with each logging setting.

Baseline quality checks compare common metrics (RMSE/log loss). Current runs additionally
record classification accuracy. A separate, untimed prediction audit reloads copies
of the frozen baseline models and current models on the same generated holdout data,
allowing direct prediction and accuracy comparisons without touching frozen artifacts.

## Evidence

- [Replay directory](../../performance-results/post-improvements-2026-10-08/)
- [Per-case comparison JSON](../../performance-results/post-improvements-2026-10-08/comparison.json)
- [Per-case comparison CSV](../../performance-results/post-improvements-2026-10-08/comparison.csv)
- [Reloaded-model prediction audit](../../performance-results/post-improvements-2026-10-08/prediction-audit.json)

The archived runtime and case manifests allow the workloads to be reproduced. Raw input
matrices are regenerated from the saved code/configurations rather than archived.
All 3,373 original baseline artifact checksums were verified unchanged after the replay
and prediction audit. Results remain local and Git-ignored.
