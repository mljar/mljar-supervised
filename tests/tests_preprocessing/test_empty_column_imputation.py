import json

import numpy as np
import pandas as pd
import pytest

from supervised.preprocessing.preprocessing import Preprocessing
from supervised.preprocessing.preprocessing_missing import PreprocessingMissingValues
from supervised.preprocessing.preprocessing_utils import PreprocessingUtils


@pytest.mark.parametrize(
    "values",
    [
        pd.Series([], dtype=object),
        pd.Series([None, np.nan], dtype=object),
        pd.Series([pd.NaT]),
        pd.Series(pd.Categorical([None, None], categories=["unobserved"])),
    ],
)
def test_no_observed_mode_returns_none(values):
    assert PreprocessingUtils.get_most_frequent(values) is None


@pytest.mark.parametrize("method", ["na_fill_median", "na_fill_mean", "na_fill_min_1"])
@pytest.mark.parametrize(
    "dtype, expected",
    [
        ("object", "_missing_value_"),
        ("string", "_missing_value_"),
        ("category", "_missing_value_"),
        ("boolean", False),
        ("Int64", 0),
        ("UInt64", 0),
        ("float64", 0.0),
        ("datetime64[ns]", pd.Timestamp("1970-01-01")),
        ("datetime64[ns, UTC]", pd.Timestamp("1970-01-01", tz="UTC")),
    ],
)
def test_empty_training_column_uses_saved_fallback_after_reload(
    dtype, expected, method
):
    if method == "na_fill_min_1" and dtype in ("Int64", "float64"):
        expected = -1
    series = pd.Series([None, None, None], dtype=dtype)
    if dtype == "category":
        series = series.cat.set_categories(["only_in_validation"])
    train = pd.DataFrame({"missing": series, "signal": [1.0, 2.0, 3.0]})
    original = train.copy(deep=True)
    imputer = PreprocessingMissingValues(["missing"], method)
    imputer.fit(train)
    actual = imputer.transform(train.copy())
    assert actual.missing.tolist() == [expected] * 3
    assert not actual.missing.isna().any()
    pd.testing.assert_series_equal(actual.signal, original.signal)
    pd.testing.assert_frame_equal(train, original)
    params = json.loads(json.dumps(imputer.to_json()))
    restored = PreprocessingMissingValues()
    restored.from_json(params)
    pd.testing.assert_frame_equal(restored.transform(train.copy()), actual)
    # Applying a learned fallback must not recompute the mode on new data.
    if dtype in ("object", "string", "category"):
        query = pd.DataFrame(
            {"missing": pd.Series(["only_in_validation", None], dtype=dtype)}
        )
        assert restored.transform(query).missing.tolist() == [
            "only_in_validation",
            expected,
        ]
        assert restored.to_json() == params


def test_empty_categorical_training_fold_is_encodable_after_reload(tmp_path):
    # Declared categories can include held-out values, but none was observed in
    # the training fold. Do not select one of those categories as its mode.
    train = pd.DataFrame(
        {"c": pd.Categorical([None] * 3, categories=["held_out"]), "signal": [1, 2, 3]}
    )
    pipeline = Preprocessing(
        {"columns_preprocessing": {"c": ["na_fill_median", "categorical_to_int"]}}
    )
    encoded, _, _ = pipeline.fit_and_transform(train.copy(), None)
    assert encoded.c.tolist() == [0, 0, 0]
    params = json.loads(json.dumps(pipeline.to_json()))
    restored = Preprocessing()
    restored.from_json(params, str(tmp_path))
    query = pd.DataFrame({"c": pd.Categorical(["held_out", None]), "signal": [4, 5]})
    transformed, _, _ = restored.transform(query, None)
    assert transformed.c.tolist() == [1, 0]
    assert transformed.signal.tolist() == [4, 5]
