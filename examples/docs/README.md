# Maintain runnable documentation recipes

Keep user-facing code in `examples/scripts/`. These standard-library tools sync
that code into docs downloads and fenced examples; they do not train models.

```bash
python examples/docs/generate_custom_validation.py
python examples/docs/generate_custom_validation.py --check
```

Edit the grouped/time script for code changes and
`docs/docs/features/custom-validation.md` for explanations. The generator owns
the marked code blocks. Record real runs separately before updating diagrams,
metrics, or evidence under `docs/docs/assets/custom-validation/`. Preserve the
logs, exact source copies, full models, reports, and split indices under
`performance-results/`. The synthetic data here teach validation mechanics;
do not present their scores as real-domain benchmarks.

## Report screenshots

The report guide uses a completed public-data example, not fabricated UI or a
fresh benchmark. Export the saved HTML, its linked audit files, and screenshots:

```bash
python examples/docs/export_report_example.py \
  performance-results/rc21-example-report-20261202 \
  docs/docs/assets/report-guide --model 15_LightGBM
```

This command requires Google Chrome. It captures the actual leaderboard and
opens a model through the report's navigation. It never trains models or edits
their scores. `evidence.json` records training provenance, browser version and
the exported report hash. When replacing this example, update its description
in `docs/docs/features/reports.md` too. Keep historical tutorial screenshots
with their original run results rather than relabeling them as new training.
