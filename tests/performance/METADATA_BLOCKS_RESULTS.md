# Bounded column metadata scan results

Training metadata now inspects strided NumPy numeric columns through contiguous blocks of at most 32 MiB. Existing classification, constant detection, scaling and target decisions are retained. Contiguous columns need no copy; extension, categorical, IP and datetime columns retain their original representation. Block construction is included in measured time.

| Actual input | Saved metadata median | Candidate median | Time reduction | Metadata peak RSS, baseline → candidate |
|---|---:|---:|---:|---:|
| 10,000 × 1,000, float64 | 0.491 s | 0.421 s | 14.3% | 0.404 → 0.436 GiB |
| 400,000 × 1,000, float64 | 26.721 s | 9.629 s | 64.0% | 3.310 → 3.348 GiB |
| 500,000 × 1,000, float64 | 34.628 s | 13.100 s | 62.2% | 4.059 → 4.096 GiB |
| 400,000 × 1,000, float32 | 27.983 s | 9.446 s | 66.2% | 1.817 → 1.860 GiB |

The 400k and 500k large cases each have three repetitions. The 10k cases have five. All 52 cases pass exact metadata, column-value and schema comparison (156 complete computed files), with unchanged input fingerprints. Mixed fixtures cover regression, binary classification and multiclass classification. [All groups and ranges](../../performance-results/metadata-blocks-2026-10-09-v2/report.md) and [saved-baseline comparison](../../performance-results/metadata-blocks-2026-10-09-v2/saved-baseline-comparison.json) are retained.

A fresh pre-change source replay on this host completed 11 cases with identical input and output hashes. Its 500k × 1,000 metadata median is 34.765 s, compared with 13.100 s for the candidate. Schema medians are 24.553 s and 26.871 s respectively. Against the saved baseline, schema medians change from 19.413 to 20.046 s at 400k rows and from 24.682 to 26.871 s at 500k rows. Schema remains a separate optimization opportunity. Metadata benchmarks measure preparation only; model behavior is checked by the repository suite.

Packing buffers increase large-case sampled metadata peak RSS by about 38 MiB. A previous yielded series can retain one preceding block; pandas may also materialize a bounded slice during consolidation. A single column larger than 32 MiB exceeds the block budget. Stage sampling can miss brief peaks; per-worker kernel high-water RSS is saved separately.

The initial experiment also packed schema columns. Its two completed large schema runs took 22.981 s and 21.471 s; that integration was reverted. The final candidate has exactly the same schema source as the fresh reference. The incomplete diagnostic experiment remains labeled separately.

Already column-contiguous 400k × 1,000 inputs looked slower in runs separated in time: saved metadata median 3.439 s, candidate 4.289 s, fresh reference 3.637 s. An additional same-process check alternated reference and candidate order on the same frame over three pairs: reference median 4.072 s, candidate 4.160 s (ratio 1.022). All outputs match and the frame remains unchanged. [Raw A/B timings](../../performance-results/metadata-blocks-2026-10-09-v2/alternating-column-layout.json) preserve the observed variability.

Full repository suite: **678 passed, 13 skipped, 0 failures/errors**, in 708.94 s. Optional RealMLP backend/GPU tests are skipped. Sources remained unchanged throughout testing. Coverage includes scaling boundaries, missing values, infinities, buffer boundaries, input immutability, IP handling, prediction/reload, partial training, resume, stacking, store cleanup and validation isolation. [Test log](../../performance-results/metadata-blocks-tests-2026-10-09/pytest.log) and [JUnit](../../performance-results/metadata-blocks-tests-2026-10-09/junit.xml) are saved.

Implementation and comparison artifacts are saved locally in `performance-results/metadata-blocks-2026-10-09-v2/`: source snapshot/archive, exact production diff, computed-output index, raw JSON, logs, resource samples, profile and validation summary. The fresh reference has its own source snapshot. Both existing baselines remain unchanged: 3,373 original files and 739 metadata baseline files verified by checksum. Performance artifacts remain outside the Git commit scope.

Reproduce the measured candidate with its frozen source:

```bash
venv/bin/python -m tests.performance.metadata_benchmark \
  --config tests/performance/configs/metadata-baseline.json \
  --source-root performance-results/metadata-blocks-2026-10-09-v2/runtime \
  --compare-to performance-results/metadata-baseline-2026-10-09-v1 \
  --output performance-results/metadata-blocks-new-run
```
