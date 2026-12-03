# Neural Network thread-control fix

AutoML no longer excludes Neural Network when `n_jobs` differs from `-1`. The wrapper
now applies the requested BLAS thread limit around fitting and prediction, including
reload predictions. Optuna NN trials receive the same setting. The benchmark harness
no longer silently substitutes `n_jobs=-1` for NN cases.

## Documentation and diagnosis

scikit-learn's [MLPClassifier](https://scikit-learn.org/1.8/modules/generated/sklearn.neural_network.MLPClassifier.html)
and [MLPRegressor](https://scikit-learn.org/1.8/modules/generated/sklearn.neural_network.MLPRegressor.html)
do not expose an `n_jobs` constructor argument. That does not prevent limiting their
numerical-library threads. scikit-learn distinguishes joblib parallelism from
[BLAS/OpenMP thread control](https://scikit-learn.org/stable/computing/parallelism.html),
which can use environment variables or `threadpoolctl`.

The defect was the wrapper's blanket exclusion, not an inability of scikit-learn MLP
to run with limited BLAS threads. `threadpoolctl` is now a declared direct dependency.
Positive `n_jobs` values set the native limit; values below `-1` resolve relative to
joblib's available CPU count, with a minimum of one. `-1` preserves the existing
ambient/environment thread settings. Limits are restored on success and exceptions.

As described by [threadpoolctl](https://github.com/joblib/threadpoolctl), these limits
apply process-wide during the call, not independently to concurrent Python threads.
No thread limit is imposed permanently. NN training settings, solver, architecture,
and stopping rules are unchanged. AutoML modes that previously excluded NN with a
finite `n_jobs` can now train it, so their model selection and total work may change.

## Comparison method

The before source snapshot includes PERF 01, PERF 02, and PERF 04, but predates this NN
fix. Both versions use two-thread environment settings. The before version uses its
previous working workaround (`n_jobs=-1`); the after version receives `n_jobs=2`.
This compares the same training work, rather than comparing a failed/excluded model
with successful training.

Alternating isolated workers run regression, binary, and 10-class classification on
1,000 × 20 datasets, three repetitions per task. Single supplementary pairs use
10,000 × 100. Sizes include a 20% external holdout. Identical generators and seeds,
120-second training budgets, and 300-second external deadlines apply to both versions.
Debug logs, lightweight stage spans, and 100 ms RAM/CPU samples are enabled; cProfile
is disabled. Native thread counts are recorded inside sklearn fit/prediction calls.

**Reproducibility:** classifier seeds reach scikit-learn directly. The existing
regressor relies on NumPy's global RNG, which AutoML's `ModelFramework.train` seeds
from the learner seed before training. The benchmark additionally initializes NumPy
at worker setup on both sides; AutoML then applies its existing learner seed. No
seed behavior was changed. The original frozen NN baseline's regression RMSE and
both classification log losses also match the new small cases exactly.

## Measured results

All 24 runs completed one trained NN model, without budget truncation. Every paired
holdout prediction/probability, target array, and saved metadata file matches exactly.
Fit and prediction calls in both versions were observed using two BLAS threads.
Reload checks passed.

| Dataset / task | Fit before → after | Peak RAM before → after | Sampled fit CPU before → after |
|---|---:|---:|---:|
| 1,000 × 20, Regression | 0.701 → 0.694 s | 323.5 → 323.2 MiB | 0.57 → 0.58 s |
| 1,000 × 20, Binary | 3.165 → 3.181 s | 343.8 → 346.2 MiB | 3.02 → 3.10 s |
| 1,000 × 20, Multiclass (10 classes) | 1.078 → 1.080 s | 337.4 → 337.1 MiB | 0.93 → 1.03 s |
| 10,000 × 100, Regression | 1.174 → 1.182 s | 338.9 → 338.9 MiB | 1.40 → 1.42 s |
| 10,000 × 100, Binary | 5.433 → 5.521 s | 355.5 → 357.3 MiB | 8.23 → 8.43 s |
| 10,000 × 100, Multiclass (10 classes) | 2.339 → 2.438 s | 354.4 → 353.9 MiB | 3.33 → 3.49 s |

Small-case entries are medians of three repetitions; medium cases are single pairs.
Timing ranges overlap in all three repeated small cases: regression 0.688–0.733 →
0.687–0.702 s, binary 3.100–3.185 → 3.178–3.193 s, multiclass 1.062–1.142 →
1.074–1.083 s. Medium-case fit increases are 0.008–0.099 s (0.7–4.2%), with no
repetitions to distinguish overhead from shared-host variability. This is a functional
thread-control fix, not evidence of a speedup.

Median peak RAM differences range from -0.5 to +2.5 MiB across these groups. Kernel
worker high-water RSS is reported; full process-tree samples remain in the artifacts.
CPU time is cumulative CPU across cores sampled inside the fit span, so it can exceed
wall time and excludes unsampled span edges. At 100 ms resolution, especially for
sub-second fits, small CPU differences are not precise overhead estimates.

| Dataset / task | Quality before = after |
|---|---:|
| 1,000 × 20, Regression | RMSE 0.551144427607 |
| 1,000 × 20, Binary | Accuracy 88.50%; log loss 0.308406130502 |
| 1,000 × 20, Multiclass (10 classes) | Accuracy 41.50%; log loss 1.557333831518 |
| 10,000 × 100, Regression | RMSE 0.600163343135 |
| 10,000 × 100, Binary | Accuracy 92.55%; log loss 1.168010520102 |
| 10,000 × 100, Multiclass (10 classes) | Accuracy 51.35%; log loss 1.242897107520 |

All 3,373 frozen original-baseline checksums remain unchanged. The original NN
baseline recorded RMSE/log loss rather than accuracy; its three recorded metric values
also match these small-case results exactly.

## Validation

Fifty-six distinct focused tests passed across existing NN behavior, native thread
limits, Optuna propagation, NN-only and mixed-algorithm AutoML fits for all three tasks,
reloads, the performance harness, and store lifecycle/resume/stacking checks.
Tests inspect actual native limits for 1, 2, -1, -2, and a negative value exceeding
available CPUs. Exception tests verify restoration.

## Saved evidence

- [Before report](../../performance-results/nn-threads-before/report.md)
- [After report](../../performance-results/nn-threads-after/report.md)
- [Comparison JSON](../../performance-results/nn-threads-comparison.json)
- [Repeated small configuration](configs/nn-threads.json)
- [Supplementary medium configuration](configs/nn-threads-medium.json)

Runtime source archives, source hashes, configurations, dependency versions, model
artifacts, holdout predictions/targets, logs, RAM/CPU samples, and thread-count events
are saved locally. Full input matrices are regenerated rather than archived. Results
remain Git-ignored; the original baseline is kept unchanged.
