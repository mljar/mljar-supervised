"""Cheap benchmark checks: output compatibility and reliable failure detection."""

import json

import pandas as pd

from tests.performance.metadata_benchmark import dataset, expand, fingerprint, worker


def small_case(**kwargs):
    return dict(
        rows=40,
        features=12,
        dtype="float64",
        order="C",
        task="regression",
        seed=17,
        mixed=True,
        **kwargs
    )


def test_dataset_is_reproducible_across_memory_layouts():
    a, y = dataset(small_case())
    b, z = dataset(dict(small_case(), order="F"))
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_series_equal(y, z)
    assert fingerprint(a, y) == fingerprint(b, z)
    b.loc[0, "feature_10"] += 1
    assert fingerprint(a, y) != fingerprint(b, z)


def test_worker_saves_actual_computed_outputs_and_preserves_inputs(tmp_path):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(small_case()))
    assert worker(case, tmp_path, "supervised.tuner.data_info:DataInfo.compute")
    result = json.loads((tmp_path / "worker.json").read_text())
    assert result["input_unchanged"]
    assert set(result["output_hashes"]) == {
        "metadata.json",
        "columns_values.json",
        "schema.json",
    }
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    schema = json.loads((tmp_path / "schema.json").read_text())
    assert metadata["columns_info"]["feature_0"] == ["constant_column"]
    assert metadata["columns_info"]["feature_1"] == ["empty_column"]
    assert len(schema) == 12
    assert result["compute_seconds"] > 0


def test_worker_records_candidate_errors(tmp_path):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(small_case()))
    assert not worker(case, tmp_path, "supervised.tuner.data_info:missing_function")
    result = json.loads((tmp_path / "worker.json").read_text())
    assert result["status"] == "error"
    assert result["exception"] == "AttributeError"


def test_expand_preserves_seed_and_actual_rows():
    cases = expand(
        {"groups": [{"case": {"rows": 500000, "features": 1000}, "repeats": 3}]}
    )
    assert len(cases) == 3
    assert {c["rows"] for c in cases} == {500000}
    assert {c["seed"] for c in cases} == {1234}
