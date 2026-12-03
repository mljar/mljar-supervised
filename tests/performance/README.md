# AutoML performance and stability benchmarks

This opt-in harness runs synthetic datasets in isolated worker processes. It changes
no library source or default logging configuration outside those workers. The
[prioritized improvement tasks](TASKS.md) link measured bottlenecks to implementation
and validation work. Saved initial runs are designated
[baseline-2026-10-08-v1](BASELINE.md) for future comparisons. Run from
the repository root in an environment with the project dependencies installed:

```bash
python -m pip install -r tests/performance/requirements.txt
python -m pytest tests/performance/test_harness.py -q
python -m tests.performance.runner --config tests/performance/configs/smoke.json
```

The default output is a new timestamped directory under ignored
`performance-results/`. `--output /absolute/new/directory` selects another destination;
existing directories are rejected to prevent accidentally resuming a trained model.
The runner prints its final report path and a stage/model/fold/RAM heartbeat every 15 seconds. No benchmark is launched by normal pytest.

## Suites and execution order

| Config | Cases | Purpose |
|---|---:|---|
| `smoke.json` | 3 | Decision Tree on all tasks, 1k rows × 20 features |
| `coverage.json` | 30 | All ten algorithms on all three tasks, small data |
| `mode-smoke.json` | 12 | All four modes on all three tasks, small data |
| `baseline.json` | 18 | Decision Tree and LightGBM on all tasks, three repeats |
| `scaling-smoke.json` | 3 | 500k × 1,000 regression; 10k × 1,000 binary; 100k × 100 multiclass |
| `algorithms.json` | 360 | All algorithms × tasks × 1k/10k/100k/500k rows × 20/100/1,000 features |
| `modes.json` | 60 | Mode defaults on five representative dataset shapes |
| `nn-threads.json` | 9 | NN on all three tasks, 1k × 20, three repetitions |
| `nn-threads-medium.json` | 3 | NN supplementary 10k × 100 comparisons |
| `perf04-validation.json` | 3 | Validation-only 500k × 1,000 allocation probes; hashes selected data |
| `perf04-large.json` | 2 | Repeated complete 500k × 1,000 Baseline confirmation |
| `stability.json` | 8 | Mixed data, missing values, high cardinality, imbalance, 50 classes; repeated fits/predictions |

Large suites are intentionally explicit. Inspect the expanded cases and select a
contiguous batch using `--offset` and `--limit` before launching expensive runs:

```bash
python -m tests.performance.runner --config tests/performance/configs/algorithms.json --dry-run
python -m tests.performance.runner --config tests/performance/configs/coverage.json
python -m tests.performance.runner --config tests/performance/configs/mode-smoke.json
python -m tests.performance.runner --config tests/performance/configs/algorithms.json --offset 330 --limit 30
```

The last command selects 500k × 1,000 datasets for all tasks and algorithms. Cases run
sequentially. Do not run benchmark supervisors concurrently when comparing timings.
Record machine load and repeat suspicious results on an otherwise idle machine.

Configuration contains `defaults`, `groups` (each with a fixed `case` and/or Cartesian
`matrix`), and optional `repeats`. Supported case fields include `rows`, `features`,
`task`, `algorithm`, `mode`, `classes`, `dtype`, `mixed`, `missing`, `cardinality`,
`imbalanced`, `seed`, `jobs`, `automl_seconds`, `optuna_seconds`, `timeout_seconds`,
`memory_gib`, `sample_seconds`, `fit_cycles`, `predict_repeats`, `regenerate_each_fit`, and `overrides` (AutoML
keyword overrides). `validation_only` runs the isolated validator probe;
`validation_kind` selects `split`, `kfold`, or `custom`. Probe worker wall time includes
post-split correctness hashing; compare its `validation_split` span for split speed.
NN comparisons can also set `numpy_global_seed`, `record_nn_threads`, and
`save_predictions` to retain explicit RNG setup, actual native limits, and holdout arrays.
Use representative three-repeat comparisons before claiming an
improvement. Repeats use the same seed; vary `seed` explicitly to test data sensitivity.

## Data and comparisons

Numeric features are independent Gaussian values, generated in bounded chunks into
one dense matrix. Targets depend on ten features plus noise. Classification bins the
signal into balanced quantile classes; the imbalanced binary variant uses a 95/5 split.
Mixed cases replace up to five columns with string categories. Missing values are
injected per column. These controlled datasets are not a substitute for real workloads.

`rows` counts the entire generated dataset: 80% is passed to AutoML and 20% is an
external holdout. Algorithm isolation uses another fixed 80/20 split inside AutoML,
one initial configuration, and disables explanations, ensemble, stacking, and feature
engineering. Mode cases preserve mode defaults, so their completed work can differ.
Requested/resolved settings and trained model statuses are saved. Library constraints
can exclude algorithms on wide/large data; failures and exclusions are evidence, not
successful timing measurements. Report quality alongside time when budgets bind.

Data generation and imports have separate spans outside fit timing. A 500k × 1,000
float64 matrix needs about 3.73 GiB before training copies, transformations, or models.
Thread environment variables are set before importing numerical libraries; `n_jobs`
is passed through unchanged. Neural Network now applies explicit BLAS limits during
fit and predict, including Optuna trials. Its `-1` default preserves ambient library
settings. See [NN thread-control results](NN_THREADS_RESULTS.md) for the documentation,
verified native limits, and paired quality/time/resource comparisons.

## Resource tracking and stage attribution

The supervisor samples worker-plus-descendant RSS every 100 ms by default and PSS
roughly once per second where supported. RSS may double-count shared memory. PSS
helps assess that difference. CPU and disk counters are snapshots of currently live
processes, not complete lifetime totals when children exit. Very short memory spikes
may be missed. Event boundaries also record worker-only RSS.

Nested stage events include monotonic timestamps, parent IDs, model/fold metadata
where available, source locations, inclusive and exclusive wall time, and exceptions.
Stage wrappers cover input handling, preprocessing, splits, learner fit/predict,
metrics, explanation, ensembling/stacking, reporting, and serialization. The library's
`_fit_level` is included where available. These wrappers depend on internal APIs and
must be checked when those APIs change. `ModelFramework.train` inherits fold context
for subsequent child operations; iterations are distinguishable by repeated events
and learner names rather than a universal iteration callback.

Absolute resident memory during a stage is not allocation ownership. High retained
memory may originate earlier, and retained allocator arenas do not establish a leak.
Use lifecycle spans to compare repeated predictions and post-cleanup memory. Stability
presets regenerate data with `seed + cycle` between independent fits so shared inputs
do not hide retained datasets. Fit results record retained store entry counts (global on the baseline revision,
instance-owned after PERF 01)
and logical bytes (which may double-count shared blocks and are not physical RSS).

## Limits and stability

A worker's external deadline includes imports, generation, fitting, and checks.
Memory limits use sampled process-tree RSS and are approximate, not OS-enforced
allocation limits. They can overshoot between samples. Leave system headroom.
On POSIX the supervisor terminates the whole worker process group and preserves
partial artifacts. SIGKILL cannot be diagnosed as OOM solely from its exit code.

AutoML's internal time budget is separate. Optuna's budget is per algorithm, so mode
comparisons must inspect actual work and the external deadline. The mode smoke suite
uses tiny budgets for functional coverage, not quality comparisons.

Statuses distinguish success, budget-limited completion, partial training, error, unsupported algorithms, algorithms excluded by library constraints,
timeout, memory limit, crash, missing result, and interrupted runs. The worker inspects
model statuses and error reports because AutoML can catch individual training errors.
Checks cover finite regression predictions, classification probability shape/range/
normalization, repeated prediction consistency, and reload consistency. Successful
runs include holdout RMSE or log loss. An assertion failure is a benchmark error.

## Artifacts and deeper investigation

Each run saves the Git revision and dirty status, host details, expanded configuration,
and worker dependency versions. Each case saves (including source hashes for dirty working trees):

- `case.json`, `worker_result.json`, `summary.json`: settings, quality, statuses, errors.
- `debug.log`, `stdout.log`, `stderr.log`: library logs, warnings, and console output.
- `events.jsonl`, `resources.jsonl`: chronological timing and resource evidence.
- `stages.json`, `memory.png`: aggregate stage costs, peak context, unfinished spans, lifecycle memory.
- `automl_*`: full model and report artifacts, including `progress.json` and `errors.md`.

The root contains `summary.csv` and `report.md`, including holdout quality, trained-model counts, and fit memory increase where available. Worker results also record the OS process high-water RSS on POSIX systems. Rebuild after interruption with:

```bash
python -m tests.performance.report performance-results/RUN_DIRECTORY
```

For selected cases, `--profile` writes worker `profile.pstats` (cProfile) for function
attribution; use `python -m pstats PATH` to inspect it. This changes timing and is not
a baseline run. Native allocation stacks require a separate native-capable allocation
profiler, such as Memray; RSS alone cannot identify allocating lines in C/C++.

Measure instrumentation overhead using the same small config with `--no-instrument
--no-debug` versus the default, repeating each. These switches retain coarse lifecycle
spans and correctness checks. Preserve those artifacts as separate runs.

Before changing library code, reduce a hotspot to a small reproducer. Then compare the
same case, seed, threads, dependency versions, settings, and correctness checks before
and after the fix. Do not add machine-specific runtime thresholds to regular CI until
repeatability is established on a dedicated runner.

## Metadata computation baseline

Run the current column-identification and app-schema computations without model
training. This benchmark uses **actual input rows**, with no external holdout:

```bash
python -m pytest tests/performance/test_metadata_benchmark.py -q
python -m tests.performance.metadata_benchmark \
  --config tests/performance/configs/metadata-baseline.json \
  --output performance-results/metadata-baseline-2026-10-09-v1
```

The configuration has 51 timing runs plus one diagnostic cProfile run. It covers
10k × 100, 10k × 1,000, 100k × 100, 400k × 1,000 and 500k × 1,000 inputs, C/F
memory layouts, float32/float64, missing values and mixed types. Mixed fixtures
include constant/all-missing, nullable integer, boolean, categorical, text and
datetime columns; small mixed datasets cover regression, binary and multiclass.
The 400k cases match the input-row count of the previous 500k total-row AutoML
benchmarks. The 500k cases here pass all 500k rows to metadata computation.

Every case saves the complete computed `metadata.json`, `columns_values.json` and
`schema.json`, not just their hashes. Repeated runs must produce identical output
hashes and input fingerprints. Raw data matrices are regenerated from the saved
recipe/seed. Dataset generation, input hashing and output serialization are outside
the measured computation. Stage spans distinguish `DataInfo.compute`, column-value
collection and app-schema computation. These measurements do not include model
training or imbalance resampling; the later full-fit checks still need to cover
those interactions.

Workers run an isolated source copy saved under the output directory, so later
workspace edits cannot change the measured implementation. `--source-root` can
select an archived source version; the default snapshots the current workspace.
Fresh sequential workers use two native threads, resource sampling, timeout and
memory guards. Reports contain medians/ranges, stage RSS peaks and overall kernel
high-water RSS. Overall high-water RSS includes setup and verification; stage RSS
is sampled and can miss short-lived allocations. Input fingerprinting precedes
timing in every worker and may warm caches. Profiling runs are excluded from the
summary timing groups. The output directory is refused if it already exists.

To assess a future implementation returning the same `DataInfo.compute` structure:

```bash
python -m tests.performance.metadata_benchmark \
  --config tests/performance/configs/metadata-baseline.json \
  --implementation supervised.tuner.candidate:compute \
  --compare-to performance-results/metadata-baseline-2026-10-09-v1 \
  --output performance-results/metadata-candidate-new-run
```

Replace the example candidate with its actual module/function. Comparisons require
identical case settings, input hashes and exact metadata/schema outputs; a mismatch
fails the run and retains its computed files for diagnosis. All candidate block
selection, conversions and copies belong inside the supplied compute function so
their time and RAM are measured. Save candidate-specific settings in source or add
a compatible entry point for each block size. Run an alternating paired baseline
and candidate experiment when deciding whether a timing change exceeds host
variation; a historical baseline alone does not establish that.

## Bounded metadata scan comparison

The [bounded column scan report](METADATA_BLOCKS_RESULTS.md) records the implemented
optimization, all 52 exact-output comparisons, a fresh reference replay, an
alternating layout check, memory tradeoffs, and the full repository test results.
