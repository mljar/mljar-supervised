# API and algorithm documentation audit — 1.4.0

Reviewed 2026-12-04 against the published wheel, not an RC installation.

- Release source: `41e3aa70c45c7f927fe68b11311ab72c0d718c62`.
- Wheel SHA256: `f70eb94575fa283691ce750db2f71599b1d9dc61adabd769275b97057cdeb822`.
- Runtime checks: Python 3.11.10, isolated installed `supervised==1.4.0`,
  working outside the source checkout with `PYTHONPATH` unset.

## Reviewed behavior

| Area | Release evidence and outcome |
| --- | --- |
| Automatic validation | Executed policy resolution at 19,999 and 20,000 rows: nested 8 outer / 1 sampled of 8 inner below the boundary, ordinary 8-fold at it. A minority of five yields 5 outer / 1 of 4 feasible inner splits. Fairness resolved to ordinary 8-fold in Explain, Perform, Compete and Optuna. Explicit-split preservation also covered by focused tests. |
| Ensembles | Reviewed `ensemble.py` and focused tests: mean fold score, 30 rounds, 1% relative error admission for new members, existing-member weight refinement, no new-run family cap. Ordinary and nested validation share this policy. |
| Classical algorithms | Compared registered defaults for classification and regression with the wheel's algorithm implementations. Replaced old hand-copied search tables. Neural Network uses scikit-learn MLP, not Keras/TensorFlow. |
| Kumo / TabICLv2 | Reviewed `sdm.py`, `sdm_search.py` and ordered-search tests. Kumo Large/16, Medium/8, Small/8; TabICLv2/8. Kumo overrides capped at 16. Fixed precision, full training context, 60,000/100,000 row admission caps, memory guards and Kumo's 500 effective-column limit. Removed contradictory subsampling and unlimited-estimator prose. |
| RealMLP / TabM | Compared registry defaults and wrapper controls with their guides: RealMLP two 64-unit layers, task-specific learning rate; TabM mini two 128-unit blocks and k=32. Checked epoch/checkpoint and memory controls. No model fits executed for this audit. |
| Feature stages | Reviewed modes, Golden Features, selection and discovery guides against release policy. All disabled by default; shared first-inner-fold supervised features carry the documented cross-outer-fold leakage caveat. Feature discovery is disabled with nested CV. |
| API docstrings | Corrected verbosity and TFM precision guidance, clarified stacking eligibility, and fixed binary AUC example to use the positive-class probability column. Validation and metric lists were already current. |

## Verification

- Strict MkDocs build passed. Only the three existing non-navigation asset pages
  were listed as informational messages.
- All 12 documentation synchronization checks passed; internal links to the
  shortened algorithm page resolve.
- 105 focused tests passed (12 training-oriented cases excluded):

```bash
python -m pytest -q \
  tests/tests_automl/test_auto_cv_policy.py \
  tests/tests_ensemble/test_selection_limits.py \
  tests/tests_ensemble/test_pooled_policy.py \
  tests/tests_tuner/test_sdm_ordered_search.py \
  -k 'not test_fit_resolves and not test_small_data_cv'
```

This is a documentation and policy audit, not a fresh benchmark or certification
of every backend/platform combination. No training logic or saved model files
were changed.
