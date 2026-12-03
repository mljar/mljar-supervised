# Initial performance baseline

The reference before performance and robustness improvements is
**baseline-2026-10-08-v1**, covering 62 executed cases across eight suites.

- [Baseline reports](../../performance-results/README.md)
- [Machine readable manifest](../../performance-results/baseline.json)
- [Artifact checksums](../../performance-results/baseline.sha256)
- [Measured findings](FINDINGS.md)

Keep these artifacts unchanged. Save future runs in new output directories and compare
against the matching baseline cases. Raw artifacts are local and ignored by Git; this
reference document does not constitute a remote backup.

## Comparison rules

Match the dataset task, rows, features, seed, validation split, algorithm or mode,
thread settings, time and memory budgets, repeated-fit options, and logging/profiling
settings. Use each run's saved manifest/configuration rather than assuming the current
preset is identical. Check dependency versions, host load, completed model counts,
and holdout quality alongside runtime and RAM.

Use `scaling-smoke` for the initial large-data comparisons, `overhead` for repeated
small-case timings with matching instrumentation settings, and `stability-smoke` for
repeated-fit retention. Use corrected `neural-network` results instead of its excluded
cases in `algorithm-coverage`. Treat `profile` as attribution evidence rather than a
normal timing baseline. Keep partial and timed-out mode results separate from completed
runs; reaching a deadline is not a successful training-time measurement.

Early runs have revision/dirty-state metadata but lack the per-file source hashes
present in newer runs. The collection is the initial executed subset, not the full
configured algorithm/mode matrix. Repeated paired measurements are needed to distinguish
small changes from noise on the shared host.

## Integrity check

From `performance-results/`, run:

```bash
sha256sum --check baseline.sha256
```

Compare against this baseline without regenerating its reports or changing its raw
artifacts. Save new summaries and comparisons outside the baseline suite directories.
