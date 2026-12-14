"""Numeric one-hot categories must survive the real JSON preprocessing path (#847)."""

import json

import numpy as np
import pandas as pd
import pytest

from supervised.preprocessing.label_binarizer import LabelBinarizer
from supervised.preprocessing.preprocessing_categorical import PreprocessingCategorical


@pytest.mark.parametrize("dtype", ["category", "object"])
@pytest.mark.parametrize(
    "categories", [[1, 2, 3], [1, 2], [1.5, 2.5, 3.5], [False, True]]
)
def test_numeric_categories_through_preprocessing_reload(dtype, categories):
    train = pd.DataFrame({"c": pd.Series(categories * 2, dtype=dtype)})
    values = [categories[-1], categories[0], 99, None]
    test = pd.DataFrame({"c": pd.Series(values, dtype=dtype), "other": [7] * 4})
    encoder = PreprocessingCategorical(["c"], PreprocessingCategorical.CONVERT_ONE_HOT)
    encoder.fit(train)
    restored = PreprocessingCategorical()
    restored.from_json(json.loads(json.dumps(encoder.to_json())))
    selected = categories[1:] if len(categories) == 2 else categories
    expected = pd.DataFrame({"other": [7] * 4})
    for value in selected:
        expected[f"c_{value}"] = (test.c == value).astype(int)
    pd.testing.assert_frame_equal(encoder.transform(test), expected)
    pd.testing.assert_frame_equal(restored.transform(test), expected)


@pytest.mark.parametrize("dtype", ["category", "object"])
def test_serialization_preserves_numeric_equality_and_fitted_state(dtype):
    encoder = LabelBinarizer()
    encoder.fit(pd.DataFrame({"c": pd.Series([1, 2, 3], dtype=dtype)}), "c")
    test = pd.DataFrame({"c": [1.0, 2.0, 3.0, np.nan, 99.0]})
    expected = pd.DataFrame(
        {"c_1": [1, 0, 0, 0, 0], "c_2": [0, 1, 0, 0, 0], "c_3": [0, 0, 1, 0, 0]}
    )
    original_values = encoder._uniq_values.copy()
    params = json.loads(json.dumps(encoder.to_json()))
    np.testing.assert_array_equal(encoder._uniq_values, original_values)
    assert encoder._uniq_values.dtype == original_values.dtype
    assert params == json.loads(json.dumps(encoder.to_json()))
    pd.testing.assert_frame_equal(encoder.transform(test, "c"), expected)
    restored = LabelBinarizer()
    restored.from_json(params)
    pd.testing.assert_frame_equal(restored.transform(test, "c"), expected)


def test_legacy_numeric_json_remains_readable():
    encoder = LabelBinarizer()
    encoder.from_json(
        {
            "new_columns": ["c_1", "c_2", "c_3"],
            "unique_values": ["1", "2", "3"],
            "old_column": "c",
            "old_column_dtype": "category",
        }
    )
    test = pd.DataFrame({"c": pd.Series([3, 1, 2, 99], dtype="category")})
    expected = pd.DataFrame(
        {"c_1": [0, 1, 0, 0], "c_2": [0, 0, 1, 0], "c_3": [1, 0, 0, 0]}
    )
    pd.testing.assert_frame_equal(encoder.transform(test, "c"), expected)


def test_missing_values_do_not_match_literal_strings():
    encoder = LabelBinarizer()
    encoder.fit(pd.DataFrame({"c": ["nan", "None", "<NA>", "x"]}), "c")
    restored = LabelBinarizer()
    restored.from_json(json.loads(json.dumps(encoder.to_json())))
    test = pd.DataFrame({"c": [np.nan, None, pd.NA, "nan", "None", "<NA>"]})
    expected = pd.DataFrame(
        {
            "c_<NA>": [0, 0, 0, 0, 0, 1],
            "c_None": [0, 0, 0, 0, 1, 0],
            "c_nan": [0, 0, 0, 1, 0, 0],
            "c_x": [0] * 6,
        }
    )
    pd.testing.assert_frame_equal(restored.transform(test, "c"), expected)


def test_full_onehot_pipeline_supports_fit_and_prediction_after_reload(tmp_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from supervised.preprocessing.preprocessing import Preprocessing

    train = pd.DataFrame({"c": pd.Series([1, 2, 3] * 20, dtype="category")})
    target = (train.c == 2).astype(int)
    pipeline = Preprocessing(
        {"columns_preprocessing": {"c": ["categorical_to_onehot"]}}
    )
    encoded, _, _ = pipeline.fit_and_transform(train.copy(), None)
    model = LogisticRegression().fit(encoded, target)
    restored = Preprocessing()
    restored.from_json(json.loads(json.dumps(pipeline.to_json())), str(tmp_path))
    # Prediction input may contain float values for the same numeric categories.
    test = pd.DataFrame({"c": pd.Series([1.0, 2.0, 3.0], dtype="category")})
    transformed, _, _ = restored.transform(test.copy(), None)
    predictions = model.predict_proba(transformed)[:, 1]
    assert roc_auc_score([0, 1, 0], predictions) == 1.0
    before, _, _ = pipeline.transform(test.copy(), None)
    np.testing.assert_array_equal(predictions, model.predict_proba(before)[:, 1])
