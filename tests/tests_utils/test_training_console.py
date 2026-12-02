import pytest

from supervised.utils.training_console import validation_label


@pytest.mark.parametrize("strategy,expected", [
    ({"validation_type": "split"}, "holdout (80% training / 20% validation)"),
    ({"validation_type": "split", "train_ratio": 0.6, "stratify": True},
     "stratified holdout (60% training / 40% validation)"),
    ({"validation_type": "kfold"}, "5-fold CV, 1 repeat"),
    ({"validation_type": "kfold", "k_folds": 8, "repeats": 2}, "8-fold CV, 2 repeats"),
])
def test_optional_validation_fields_use_validator_defaults(strategy, expected):
    assert validation_label(strategy) == expected
