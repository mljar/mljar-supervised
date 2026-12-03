# Metadata computation baseline

`metadata-baseline-2026-10-09-v1` is the reference for evaluating pandas reductions
and bounded column blocks. All 51 timing cases and one diagnostic profile completed
successfully. All repeated computed outputs match exactly, and input fingerprints
remain unchanged. Thirteen benchmark/harness checks and an isolated comparison
smoke run pass.

| Actual input, float64 | Metadata median | App schema median | Metadata sampled peak RSS |
|---|---:|---:|---:|
| 10k × 1,000, row-contiguous | 0.491 s | 1.211 s | 0.404 GiB |
| 400k × 1,000, row-contiguous | 26.721 s | 19.413 s | 3.310 GiB |
| 400k × 1,000, column-contiguous | 3.439 s | 12.996 s | 3.310 GiB |
| 500k × 1,000, row-contiguous | 34.628 s | 24.682 s | 4.059 GiB |

These are metadata-only inputs, without an external holdout, model training or
imbalance resampling. The 400k rows match the training-row count of previous 500k
full-fit benchmarks; the 500k row cases here process all 500k rows. Metadata compute
means `DataInfo.compute`; column-value collection has its own timings. This is not
exactly the earlier `_save_data_info` span. Dataset generation, fingerprints and
serialization are outside computation timing. Fingerprinting warms input caches.
The report includes per-group ranges, column-value timings and overall high-water
RSS separately; sampled stage peaks may miss short allocations.

C/F layout pairs have identical inputs and byte-identical metadata, column values
and schemas. Layout construction is outside timing. The observed difference guides
an optimization; candidate measurements must include their layout conversion and
block-copy costs. On this shared host, use alternating reference/candidate runs to
establish an improvement beyond run variation.

The matrix also covers float32, missing values, constant/all-missing columns,
nullable integer, categorical, boolean, datetime and text columns. Mixed datasets
cover regression, binary and multiclass tasks. Existing library equivalence tests
remain necessary for scaling boundaries, supported infinities and other edge cases.
A successful metadata benchmark does not replace full-fit prediction, reload,
resampling or cleanup validation.

## Saved computed outputs

Each of 52 cases saves three full JSON outputs, making **156 computed files**:

- `metadata.json`: column transformations and target metadata.
- `columns_values.json`: values collected for metadata/app use.
- `schema.json`: complete feature schemas, defaults and distributions.

[The output index](../../performance-results/metadata-baseline-2026-10-09-v1/computed-outputs.json)
records paths, configurations and input/output hashes. Raw matrices are regenerated
from the saved seed and archived recipe; they are not persisted. The baseline also
includes runtime sources, dependency versions, logs, resource samples and profiles.
It is local and gitignored, not a remote backup.

The first run detected workspace source changes at final verification. It remains
an unverified diagnostic. The accepted run uses an isolated copy of the library
captured at request start, including the previous performance improvements and
excluding the concurrent IP-address additions. Source hashes identify that version;
the repository HEAD changed during this work. All 3,373 original baseline files
remain unchanged. The new baseline has its own designation and checksums.

## Future comparisons

See the [benchmark instructions](README.md#metadata-computation-baseline). Workers
snapshot their selected source before running. To repeat the fixed reference:

```bash
python -m tests.performance.metadata_benchmark \
  --config tests/performance/configs/metadata-baseline.json \
  --source-root performance-results/metadata-baseline-2026-10-09-v1/runtime \
  --output performance-results/metadata-reference-new-run
```

A candidate supplies the same compute interface using `--implementation` and
compares saved outputs using `--compare-to`. Changed outputs or input fingerprints
fail the comparison and retain diagnostic files. Freeze the candidate version and
verify the baseline checksums before comparisons. Preserve the existing directories.

[Full report](../../performance-results/metadata-baseline-2026-10-09-v1/report.md) ·
[Machine-readable report](../../performance-results/metadata-baseline-2026-10-09-v1/report.json) ·
[Baseline designation](../../performance-results/metadata-baseline-2026-10-09-v1/baseline.json)
