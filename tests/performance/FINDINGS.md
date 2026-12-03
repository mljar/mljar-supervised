# Initial performance investigation — 2026-10-08

The external harness is implemented; no library behavior has been changed. These are
initial measurements from the available Linux host (36 logical CPUs, approximately
251 GiB RAM), using two training threads for the executed smoke/diagnostic cases.
Other workloads were present. Treat timings as local observations, not CI thresholds
or claims about all algorithms. Each case has its exact configuration and dependency
versions in the artifacts; newer cases include source hashes and host-load snapshots.

## Evidence and improvement candidates

1. **Column metadata inspection dominates the large numeric Baseline case.**
   For 500,000 total rows × 1,000 float64 features, 400,000 rows went to AutoML and
   100,000 to the external holdout. Overall worker time was 87.31 seconds, fit time
   74.31 seconds, and `_save_data_info` took 61.26 seconds (82% of fit time).
   A separate cProfile diagnostic on 10,000 × 1,000 data attributed 2.93 seconds to
   `DataInfo.compute`, including repeated null filtering/type checks across columns.
   The code also sorts unique values to detect constant columns.
   Candidate: cache null masks and dtype decisions, avoid filtering numeric columns
   just to classify their dtype, and investigate a cheaper constant-column check.
   Preserve behavior for nullable, categorical, datetime, text, and all-missing columns.
   Sources: [data_info.py](../../supervised/tuner/data_info.py) and
   [preprocessing_utils.py](../../supervised/preprocessing/preprocessing_utils.py).

2. **Validation splitting creates a substantial RAM peak.**
   The same large case started fit at 4.05 GiB worker RSS and peaked at 10.00 GiB,
   a 5.94 GiB increase. `ValidationStep.get_split` was active at the sampled peak and
   took 10.05 seconds. `load_data` is an in-memory lookup, despite its filename-based
   interface: `Store.get` calls `copy.deepcopy`, then `train_test_split` builds split
   outputs while the original input remains live. This is strong evidence for
   investigating overlapping full-data copies, not a native allocation-stack trace.
   Candidate: avoid the redundant pre-split copy where mutation safety permits,
   and compare split/index handling with the same dataset and correctness checks.
   Sources: [utils.py](../../supervised/utils/utils.py) and
   [validator_split.py](../../supervised/validation/validator_split.py).

3. **Binary additional metrics repeat expensive validation work.**
   On 1,000 × 20 binary data with Decision Tree, ordinary runs spent roughly two
   seconds computing additional metrics, dwarfing the tree's fit call. cProfile
   recorded 303 `precision_recall_fscore_support` calls and 910 `_check_targets`
   calls during the threshold sweep. The profiled computation took 4.56 seconds;
   that inflated diagnostic time must not be compared directly with normal timings.
   Candidate: derive threshold metrics from shared confusion counts, potentially
   using cumulative counts over sorted scores. Preserve thresholds, weights, ties,
   zero-division behavior, reported scores, and fairness behavior.
   Source: [additional_metrics.py](../../supervised/utils/additional_metrics.py).

4. **The global data store retains entries across independent fits.**
   With regenerated datasets and new result directories, the first completed
   three-fit stability case retained 2 → 4 → 6 store entries after deleting models
   and collecting garbage. These entries hold training data and targets; the store
   is class-level and the inspected implementation provides no cleanup operation.
   Candidate: define data ownership and cleanup across fit completion, errors,
   resume, and stacking. RSS growth alone is not proof of a leak, but the retained
   references are directly observable. In the 20,000 × 100 regression case, retained
   logical data grew from 12.9 MB to 38.8 MB over three fits, while post-cleanup RSS
   rose from 342.3 MiB to 392.1 MiB. Not all of that RSS increase is attributable to
   the store. Per-cycle counts, logical sizes, and cleanup RSS are saved.
   Source: [utils.py](../../supervised/utils/utils.py).

## Coverage and measurement checks

- All three initial task smoke cases passed prediction and reload checks.
- Initial ten-algorithm coverage: 27/30 passed. The three Neural Network cases were
  excluded by the original AutoML thread restriction. Those historical reruns
  used the `n_jobs=-1` workaround, retaining numerical-library environment limits;
  all three Neural Network reruns passed. This was a configuration constraint,
  not evidence of a learner crash.
- All four modes were exercised on all three tasks. Two completed all attempted
  models, seven finished with partial training under short budgets, and three
  Optuna cases reached the external 75-second deadline. Those Optuna runs had
  one-second per-algorithm tuning budgets, which do not bound subsequent full
  training/stacking. Timeout traces and partial artifacts were preserved.
- The 500k × 1,000 regression/Baseline, 10k × 1,000 binary/LightGBM, and
  100k × 100 multiclass/Decision Tree scaling cases all passed.
- Three repeated instrumented binary Decision Tree runs had median fit time
  2.943 seconds versus 2.904 seconds without detailed instrumentation/debug logs
  (about 1.3% difference on this case). All six had identical holdout log loss
  0.4891841588. Three repeats are insufficient to generalize overhead to every mode.
- All three repeated-fit stability cases passed, including mixed categorical data
  with missing values, 50-class classification, and regenerated regression inputs.
- Nine small harness tests cover timing, descriptors/restoration, matrix expansion,
  dataset reproducibility, partial event reads, process-tree cleanup, memory limits,
  and crashes.

## Local artifacts

These runs form [baseline-2026-10-08-v1](BASELINE.md). Keep baseline artifacts unchanged
and save optimization results separately.

- [Initial task smoke runs](../../performance-results/initial-smoke/report.md)
- [Initial algorithm coverage](../../performance-results/algorithm-coverage/report.md)
- [Mode coverage](../../performance-results/mode-coverage/report.md)
- [Corrected Neural Network runs](../../performance-results/neural-network/report.md)
- [Larger datasets](../../performance-results/scaling-smoke/report.md)
- [Instrumentation overhead](../../performance-results/overhead/report.md)
- [Function profiles](../../performance-results/profile/report.md)
- [Repeated-fit stability](../../performance-results/stability-smoke/report.md)

Each report has accompanying JSON/CSV evidence, RAM plots, debug logs, and model
artifacts. cProfile files are under the profile case directories. The full 360-case
algorithm scaling suite and 60-case mode suite are configured but have not been run;
these findings prioritize the next investigations. Native allocation tracing remains
a separate diagnostic step if exact allocation ownership is needed.

## PERF 01 follow up

The owned-store cleanup is implemented. Ten paired fits retained zero store entries
after every fit, with identical holdout scores and lower final RAM. App metadata
preservation adds measurable fit time. See [implementation results](PERF01_RESULTS.md).
The original baseline artifacts remain unchanged.

## PERF 02 follow up

Column metadata inspection now reuses masks and categorical counts and avoids sorting
numeric columns to detect constants. Three 10k × 1,000 repetitions reduced median
metadata time from 1.652 s to 0.413 s. At 500k × 1,000 it fell from 64.087 s to
25.343 s; full fit fell from 177.023 s to 137.193 s. Peak RAM was effectively unchanged,
and metadata, validation predictions, and holdout quality matched exactly.
See [PERF 02 results](PERF02_RESULTS.md) for scope, limitations, and saved evidence.

Both sides include PERF 01. App-schema generation remains a substantial follow-up:
large-case `_save_data` self time was about 99 s on both versions. The frozen original
baseline predates this eager app-schema calculation and should not be used to isolate
PERF 02's effect. All original baseline checksums remain unchanged.

## PERF 04 follow up

Validators now select isolated subsets directly from the owned store. On three
500k × 1,000 probes, median validation peak fell from 10.016 GiB to 7.035 GiB and
split time from 10.473 s to 0.774 s. All selected-data hashes matched exactly.

Two paired full fits confirmed a lower overall peak (10.018 → 8.826 GiB), with median
fit time falling from 139.352 s to 129.292 s and unchanged metadata, indices, predictions,
and holdout quality. The remaining peak moved to preprocessing; numeric clipping's
intermediates are a candidate for a separate allocation investigation. App-schema
statistics remain the largest time cost. See [PERF 04 results](PERF04_RESULTS.md) for
methods, compatibility checks, limitations, and saved evidence. The original baseline
is unchanged.

## NN thread-control follow up

The Neural Network exclusion was unnecessarily restrictive. sklearn MLP has no
`n_jobs` constructor argument, but supports numerical-library thread limits through
`threadpoolctl`. The wrapper now scopes explicit BLAS limits to fitting/prediction,
restores the previous settings, and propagates the limit to Optuna trials. The harness
passes `n_jobs` through unchanged.

Twenty-four paired NN runs (all three tasks, 1k × 20 and 10k × 100) produced exactly
matching holdout predictions and quality. Native calls used the requested two threads.
Small-case timing ranges overlap; single medium cases add 0.008–0.099 s. Peak RAM
changes are small (-0.5 to +2.5 MiB across group medians), with no demonstrated speedup.
See [NN thread-control results](NN_THREADS_RESULTS.md) for accuracy, RMSE/log loss,
time, RAM, CPU evidence, source documentation, and limitations. Original baselines
are unchanged. General exclusion diagnostics in PERF 06 remain a separate task.

## Cumulative baseline replay

All 62 original baseline cases were replayed after PERF 01, PERF 02, PERF 04, and the
NN fix: 51 successes, 7 partial runs, 3 timeouts, and 1 error, versus 49/7/3/3 originally.
The three NN exclusions are repaired. The new error is the 500k × 1,000 Baseline case:
preparation exceeded the original 90-second training budget and no model was produced.

With a separately increased budget, that case retains identical predictions/RMSE but
fit time increases from 74.31 s to 130.75 s. Column metadata falls from 61.26 s to
26.57 s and splitting from 10.05 s to 0.74 s, but eager app-schema statistics add about
100 s. Optimizing that work is now the main performance priority. The cumulative
changes should not be presented as a general training speedup.

All 44 comparable non-profile cases preserve recorded quality. An untimed reload
audit of 54 completed-fit pairs confirms identical accuracy/quality and predictions
within 1.8e-15. Store entries remain zero across repeated fits, while automatic-mode
outputs can differ because model sets and budget-dependent choices changed. See the
[cumulative report](POST_IMPROVEMENTS_RESULTS.md) for every outcome, time/RAM tables,
mode quality changes, limitations, and artifact links. Original baseline checksums
remain unchanged.


## App schema follow-up

The app-schema optimization resolves the large-case original-budget failure. Three
500k × 1,000 fits complete in 47.51–47.73 s versus the frozen baseline's 74.31 s.
The 62-case replay now has 52 successes, 7 partial runs, 3 timeouts, and no errors.
All 45 comparable fixed-work cases preserve quality within floating-point tolerance;
54 reloaded fit pairs preserve accuracy/quality, and 68 saved schemas match exactly.
Ten fresh fits retain zero store entries. The other two scaling cases remain slightly
slower than their original single observations. See [app schema results](APP_SCHEMA_RESULTS.md)
for timings, memory, mode outcomes, tests, and artifacts. The earlier cumulative
report remains a historical record of the regression before this follow-up.
