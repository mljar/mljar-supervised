# AutoML speed and robustness tasks

Prioritize the four measured bottlenecks from the [initial findings](FINDINGS.md),
then improve time-budget handling and configuration errors. Checkboxes show completion.
P1 tasks address measured runtime, memory, or retained-data problems. P2 tasks improve
failure handling and protect the gains with broader coverage.

## P1 improvements

### PERF 01 Release data retained by the global store

- [x] Define ownership and cleanup for each AutoML instance's stored data.

Implemented and validated on 2026-10-08. See [PERF 01 results](PERF01_RESULTS.md),
including the measured runtime tradeoff from preserving app metadata.

**Evidence:** Store entries grew from 2 to 4 to 6 across three independent fits.
The 20k × 100 regression case retained 12.9 MB, 25.9 MB, and 38.8 MB of logical data.

**Work:** Audit all users of `Store.data`. Release data when it is no longer needed,
including exception paths. Preserve data required for resumable training and stacking;
do not clear another live AutoML instance's entries. Avoid relying solely on garbage
collection or object finalizers for cleanup.

**Files:** [utils.py](../../supervised/utils/utils.py),
[base_automl.py](../../supervised/base_automl.py), and store consumers in validation/tuning.

**Done when:** Repeated fits with new datasets and result directories no longer retain
obsolete datasets. Tests cover success, exceptions, partial training, resume, stacking,
and two live instances. Record store counts and post-cleanup RAM over at least ten
fits; distinguish allocator caching from live references. Prediction and reload checks pass.

### PERF 02 Reduce repeated work in column metadata inspection

- [x] Compute reusable column information once and avoid unnecessary scans and copies.

Implemented and validated on 2026-10-08. See [PERF 02 results](PERF02_RESULTS.md)
for paired timing, RAM, metadata equality, and model correctness checks.

**Evidence:** `_save_data_info` took 61.26 seconds of a 74.31-second fit on the
500k × 1,000 Baseline case. Profiling a smaller wide dataset confirmed repeated null
filtering and dtype checks in `DataInfo.compute`.

**Work:** Reuse null masks and type decisions. Check numeric dtypes before filtering
values solely to determine type. Investigate constant-column detection that avoids
sorting every unique value. Preserve existing feature and target classifications.

**Files:** [data_info.py](../../supervised/tuner/data_info.py),
[preprocessing_utils.py](../../supervised/preprocessing/preprocessing_utils.py).

**Done when:** Metadata matches the existing implementation on numeric, nullable,
categorical, datetime, text, constant, and all-missing columns, including supported
infinity cases. Three repeated 10k × 1,000 comparisons show a reduction beyond run
variability, confirmed on 500k × 1,000. Peak RAM and model correctness do not regress.

### PERF 03 Reuse confusion counts in binary metrics

- [ ] Replace repeated metric validation during the threshold sweep with shared computation.

**Evidence:** The binary diagnostic recorded 303 precision/recall/F-score support calls
and 910 target-validation calls. Additional metrics took roughly two seconds in ordinary
1k × 20 Decision Tree runs.

**Work:** Preserve the existing threshold candidates and selection rules. Derive accuracy,
precision, recall, F1, and MCC from shared counts; evaluate cumulative counts over sorted
scores if useful. Keep this change separate from changing the threshold-selection policy.

**File:** [additional_metrics.py](../../supervised/utils/additional_metrics.py).

**Done when:** Results match the previous implementation within documented numerical
tolerances, including sample weights, tied/constant scores, fewer than 100 observations,
zero denominators, supported label encodings, and fairness outputs. Compare small and
large binary cases. Record lower metric time and unchanged chosen thresholds/predictions.

### PERF 04 Remove redundant full dataset copies during validation

- [x] Reduce overlapping copies without allowing preprocessing to mutate shared inputs.

Implemented and validated on 2026-10-08. See [PERF 04 results](PERF04_RESULTS.md):
three large validation repetitions and two complete-fit pairs, with unchanged outputs.

**Evidence:** The 500k × 1,000 case peaked at 10.00 GiB RSS during validation splitting,
versus 4.05 GiB before fit. Splitting took 10.05 seconds. `Store.get` deep-copies the
stored frame before the split creates its outputs.

**Work:** After PERF 01 establishes ownership, trace copies through store retrieval,
split/k-fold/custom validation, and preprocessing. Remove only copies proven redundant.
Consider selecting rows directly from stored data. Keep backing data immutable to callers.
Use allocation profiling if stage measurements cannot establish where copies originate.

**Files:** [utils.py](../../supervised/utils/utils.py),
[validator_split.py](../../supervised/validation/validator_split.py),
[validator_kfold.py](../../supervised/validation/validator_kfold.py),
[validator_custom.py](../../supervised/validation/validator_custom.py).

**Done when:** The large-case peak drops reproducibly below its paired baseline and split
time does not regress. Tests verify split indices, seeds, stratification, custom folds,
weights, sensitive features, missing values, and input immutability. Repeated folds and
multiple models must not affect one another's data or predictions.

### PERF 01 follow-up Reduce app schema overhead

- [x] Preserve app metadata after store cleanup without exhausting the original training budget.

Completed on 2026-10-08. Column-local buffers, reused cleaned values, and threshold
checks reduce repeated schema scans while preserving exact output. Three large
original-budget fits take 47.51–47.73 s versus the original 74.31 s, with unchanged
quality and no material peak-RAM regression. All 62 original cases were replayed;
224 focused checks pass, 68 saved schemas match, and ten fits retain zero store entries.
The optional under-10-second schema target remains unmet (16.66 s in the isolated
large probe); other scaling workloads are not uniformly faster. See
[app schema results](APP_SCHEMA_RESULTS.md) for limitations and saved evidence.

## P2 robustness and regression protection

### PERF 05 Make time budget outcomes explicit

- [ ] Audit budget checks across tuning, training, explanations, reporting, and stacking.

**Evidence:** All three Optuna smoke cases reached the external 75-second deadline despite
one-second per-algorithm tuning budgets. Optuna tuning budgets do not currently bound the
whole pipeline; this observation alone does not establish a contract violation.

**Work:** Document current budget semantics and preserve them by default. Improve checks
at safe stage boundaries where an overall budget applies. If a new overall Optuna budget
is needed, make it explicit rather than repurposing its per-algorithm setting. Record why
models or stages stop, and preserve usable completed results. Keep the external supervisor
for native calls that cannot be interrupted cooperatively.

**Files:** [base_automl.py](../../supervised/base_automl.py),
[total_time_constraint.py](../../supervised/callbacks/total_time_constraint.py),
[Optuna tuner](../../supervised/tuner/optuna/tuner.py).

**Done when:** Tests cover expiry before a stage, during tuning, between folds, and before
stacking. Completed models remain usable; partial results and skipped work have explicit
reasons. Measure overrun by stage and document operations without a hard deadline guarantee.

### PERF 06 Report incompatible algorithm settings before training

- [ ] Explain algorithm exclusions and fail early when no runnable algorithms remain.

**NN root cause fixed on 2026-10-08:** explicit thread limits now work during fitting,
prediction, and Optuna tuning; see [NN thread-control results](NN_THREADS_RESULTS.md).
The broader exclusion-reporting and early-empty-selection checks below remain pending.

**Evidence:** Explicit `n_jobs` disabled Neural Network in the original isolated cases,
which later failed with `No models produced`. Required-setting reruns passed all three tasks.

**Work:** Report requested and resolved algorithms with exclusion reasons after applying
constraints. For an explicit algorithm selection that becomes empty, return an actionable
error before expensive data preparation. Preserve current automatic exclusions and thread
semantics; do not silently remove a user's thread limit to enable Neural Network.

**Files:** [base_automl.py](../../supervised/base_automl.py),
[automl.py](../../supervised/automl.py).

**Done when:** Tests cover Neural Network/thread settings, large-data Linear exclusions,
and multiclass constraints. Empty selections explain the remedy; mixed valid/invalid
selections preserve intended training behavior and disclose exclusions.

### PERF 07 Complete broader validation of the improvements

The 62 originally executed baseline cases have been replayed; see the
[cumulative report](POST_IMPROVEMENTS_RESULTS.md). This found a large-data budget
regression from eager app-schema computation. The full 360/60-case matrices remain
unexecuted, and cumulative speed improvements are not established.

- [ ] Run the configured scaling and stability suites in bounded batches after P1 changes.

**Work:** Start with the reproducer for each change, then small algorithm/mode coverage,
then the 360 algorithm cases and 60 mode cases. Repeat representative completed cases
three times. Run missing-value, categorical, imbalance, 50-class, and repeated-fit cases.
Add native allocation diagnostics only for unresolved memory peaks.

**Files:** [benchmark configurations](configs/), [runner.py](runner.py), [report.py](report.py).

**Done when:** Publish paired before/after runtime, stage time, RAM, quality, and failure
outcomes. Separate complete, partial, excluded, and externally terminated cases. Every
unexecuted or failed case has an explicit reason. Do not infer a speedup from less completed
work or reduced prediction quality.

### PERF 08 Add focused regression checks

- [ ] Protect each accepted optimization with correctness tests and repeatable benchmarks.

**Work:** Add small library tests with each P1/P2 implementation. Keep expensive matrix
runs opt-in. Add a small performance smoke job to CI using existing repository conventions;
use controlled scheduled/manual runs for larger comparisons. Establish variance before
introducing runtime/RAM thresholds on a dedicated runner.

**Files:** Relevant library tests, [test_harness.py](test_harness.py), and CI configuration.

**Done when:** CI catches changed metrics, mutated inputs, retained store ownership errors,
and incorrect failure handling. Performance comparisons retain source/configuration
provenance and flag regressions without relying on arbitrary timings from a shared host.

## Execution and completion rules

Keep each optimization separate. PERF 01 establishes ownership for PERF 04;
PERF 01, PERF 02, and PERF 04 are implemented. PERF 03 remains pending.
PERF 05 and PERF 06 can follow independently. Add the relevant PERF 08 checks with each
change; finish broader PERF 07 validation after the targeted results are sound.

For every completed task, attach its reproducing configuration, before/after median and
range on the same environment, RAM measurements, correctness results, and remaining
tradeoffs. Use unprofiled runs for speed comparisons and diagnostic runs for attribution.
Update [FINDINGS.md](FINDINGS.md) with verified improvements and mark the corresponding
checkbox only after its completion criteria pass.
