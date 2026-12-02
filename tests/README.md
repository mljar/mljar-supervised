# Running tests

## Python compatibility

CI matrices cover Python 3.11, 3.12, 3.13, and 3.14 (standard GIL-enabled
CPython). Matrix entries describe scheduled checks, not a guarantee that every
platform or optional backend passes.

| Workflow | Scope |
| --- | --- |
| Tests | Full test suite on Linux |
| Feature discovery | Base installation and feature discovery on Linux, Windows, and macOS |
| Native compatibility guard | Base training and native-library compatibility checks on Linux, Windows, and macOS |
| Optional neural models | RealMLP, TabM, and nested refits on Linux CPU |
| Optional SDM models | Kumo and TabICLv2 on Linux CPU |
| Exported prediction apps | Isolated author/runtime environments on Linux, Windows, and macOS |
| Installation checks | pip and pip inside Conda on Windows |
| Smoke test PyPI install + train | Manually selected published release on Linux, Windows, and both macOS architectures |

Base-only runs skip neural refit tests when Torch or pytabkit is absent. The
optional neural workflow installs those dependencies and runs the same tests.
App checks register a kernel in the runtime environment and assert its Python
version and environment inside each executed notebook.

The frozen RC21 wheel passed local Linux x86-64 CPU checks on Python 3.13.13
and 3.14.4: base and optional installation, classic/neural/TFM training and reload,
sampled nested validation, feature discovery, and generated-app execution.
These local checks used PyTorch 2.11.0+cpu, pytabkit 1.7.3,
structured-data-models 0.2.1, and Mercury 3.2.13. They do not establish Windows,
macOS, CUDA, or free-threaded Python compatibility; check the corresponding CI
results before making release support claims.

Follow the [full suite](https://github.com/mljar/mljar-supervised/actions/workflows/run-tests.yml),
[feature discovery](https://github.com/mljar/mljar-supervised/actions/workflows/feature-discovery.yml),
[native compatibility](https://github.com/mljar/mljar-supervised/actions/workflows/native-compatibility.yml),
[neural models](https://github.com/mljar/mljar-supervised/actions/workflows/realmlp.yml),
[foundation models](https://github.com/mljar/mljar-supervised/actions/workflows/sdm.yml), and
[exported apps](https://github.com/mljar/mljar-supervised/actions/workflows/apps.yml)
for the tested commit and per-platform outcomes. Python version classifiers
identify the versions targeted by these checks; they do not imply that every
optional backend supports every accelerator or interpreter build.

## Test commands

To run all tests:

```
pytest tests -v -x
```

To run tests for `algorithms`:

```
pytest tests/tests_algorithms -v -x -s
```

For opt-in performance and RAM benchmarks, see [performance/README.md](performance/README.md).
Initial measured bottlenecks are documented in [performance/FINDINGS.md](performance/FINDINGS.md).
