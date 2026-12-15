import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from supervised.preprocessing.text_transformer import TextTransformer


def fitted_transformer(reload):
    transformer = TextTransformer()
    transformer.fit(pd.DataFrame({"text": ["apple orange", "banana apple"]}), "text")
    if reload:
        params = json.loads(json.dumps(transformer.to_json()))
        transformer = TextTransformer()
        transformer.from_json(params)
    return transformer


@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize("values", [[None], [None, np.nan, pd.NA], []])
def test_missing_only_batch_keeps_feature_schema_without_vectorizing(reload, values):
    transformer = fitted_transformer(reload)
    frame = pd.DataFrame(
        {"text": pd.Series(values, dtype="object"), "number": range(len(values))}
    )
    frame.index = pd.Index([7] * len(frame), name="row")
    expected = frame.drop(columns="text")
    for name in transformer._new_columns:
        expected[name] = 0.0
    before = json.loads(json.dumps(transformer.to_json()))
    with patch.object(
        transformer._vectorizer,
        "transform",
        side_effect=AssertionError("empty TF-IDF batch"),
    ):
        actual = transformer.transform(frame.copy())
    pd.testing.assert_frame_equal(actual, expected)
    assert json.loads(json.dumps(transformer.to_json())) == before


@pytest.mark.parametrize("reload", [False, True])
def test_mixed_text_batch_matches_individual_rows(reload):
    transformer = fitted_transformer(reload)
    frame = pd.DataFrame(
        {
            "text": [None, "apple orange", "", "unseenword", pd.NA, "banana"],
            "number": range(6),
        },
        index=[9, 3, 3, 4, 8, 1],
    )
    expected = frame.drop(columns="text")
    features = transformer._vectorizer.transform(frame.text.fillna("")).toarray()
    expected[transformer._new_columns] = features
    pd.testing.assert_frame_equal(transformer.transform(frame.copy()), expected)
    individual = pd.concat(
        [transformer.transform(frame.iloc[[i]].copy()) for i in range(len(frame))]
    )
    pd.testing.assert_frame_equal(individual, expected)
