# PERF 01 owned training store results

PERF 01 is implemented. Each active fit owns its training store; a `finally` block
clears it on success, exceptions, and Python interruption. The tuner, model framework,
and validators share that explicit runtime dependency. No store is serialized into
model parameters. Deep-copy reads remain unchanged for input isolation.

## Ten fit comparison

The comparison uses 20,000 total rows × 100 features, regression with Baseline,
2 threads, ten consecutive fits with new datasets, and three repeated prediction
checks per fit. Seeds advance from 1234 through 1243. Each fit uses a new results
directory; holdout and reload checks run each cycle.

The before run used a Git archive of the original library revision
`c6fa22b6888bedc4189458608e19508eabbc9be9` with the compatible current benchmark harness.
The after run used the final working tree. Both have per-file source hashes. They
ran sequentially on the same shared host; this is a lifecycle comparison across ten
datasets, not ten identical-data timing replicates.

| Measurement | Before | After |
|---|---:|---:|
| Store entries after fit 1 | 2 | 0 |
| Store entries after fit 10 | 20 | 0 |
| Post-cleanup RSS after fit 10 | 499.4 MiB | 362.6 MiB |
| Median fit time | 0.780 s | 1.073 s |
| Fit time range | 0.753–0.817 s | 1.040–1.138 s |
| Worker elapsed time | 14.34 s | 17.25 s |
| Holdout RMSE across all ten datasets | Reference | Exactly equal |

Final post-cleanup RSS was approximately 27% lower. Retained store entries and logical
bytes were zero after every optimized fit. RSS increased initially and then plateaued
near 363 MiB, consistent with memory reuse; RSS alone does not identify allocation
ownership. The reference run increased from 342 MiB to 499 MiB as entries accumulated.

**Runtime tradeoff:** fit time increased by approximately 0.29 seconds per fit in this
case. App generation previously obtained statistics from the retained full dataset;
those compact statistics are now computed during fit and saved in `data_info.json`.
This preserves app defaults, choices, ranges, and distributions after cleanup/reload.
The numeric calculation reuses dtype checks and stops decimal-precision scanning once
the result cannot change. Further optimization of metadata work remains separate;
this change is a memory-lifecycle improvement, not a demonstrated training speedup.

## Recovery and compatibility

- Generated fairness and error-boosting weights are atomically checkpointed before
  progress can reference them. They can be loaded into a fresh store on resume.
- Original inputs are supplied again to `fit`; stacked inputs are regenerated from
  those inputs and saved predictions. A stale disk path is not treated as a live frame.
- Resume now accepts a valid progress directory before the first model is saved.
- Loaded model losses are converted back to numbers so comparisons with new models
  work. Loading on the same instance replaces its model list instead of duplicating it.
- App schemas persist separately from training data. Optional UI-statistics failures
  fall back to existing defaults without failing otherwise valid training.
- Internal `dump_data`/`load_data` callers now supply `store=` explicitly. Generated
  weight checkpoints remain on disk for recovery; original full training frames are
  not newly persisted by this change. Older saved models retain their app-schema fallback.

## Validation

Seventy-four focused tests passed across store units, validation, lifecycle, resume,
app generation/local/publishing behavior, tuner tests, and the benchmark harness.
A separate fairness integration test passed, for 75 focused tests in total.

Coverage includes successful and partial fits, exceptions and KeyboardInterrupt,
isolation with another active fit, checkpoint write failure, generated-weight resume,
stacked resume on both new and existing instances, stale stacked paths, custom folds,
weights/sensitive features, input isolation, model reload, and app metadata consistency.

Regression, binary, and multiclass smoke cases all passed with exactly the same holdout
scores as the saved original smoke baseline. The ten-fit run also checked predictions
and reloads on every cycle. All 3,373 original baseline artifact checksums were verified;
none of those frozen artifacts were changed.

## Saved evidence

- [Original-code ten-fit report](../../performance-results/perf01-before/report.md)
- [Final owned-store ten-fit report](../../performance-results/perf01-verified/report.md)
- [Three-task smoke report](../../performance-results/perf01-smoke/report.md)
- [Comparison JSON](../../performance-results/perf01-comparison.json)

The benchmark manifests contain the exact configurations. Use fresh output directories
when repeating comparisons. These artifacts remain local and Git-ignored.
