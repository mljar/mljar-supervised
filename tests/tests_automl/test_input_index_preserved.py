import pandas as pd
from sklearn import datasets

from supervised import AutoML


def test_fit_and_predict_keep_caller_index(tmp_path):
    values, target = datasets.make_classification(
        n_samples=120, n_features=4, n_redundant=0, random_state=42
    )
    index = pd.Index(range(1000, 1240, 2))
    X = pd.DataFrame(values, columns=list("abcd"), index=index)
    y = pd.Series(target, index=index)
    X_train, y_train = X.iloc[:90], y.iloc[:90]
    X_test = X.iloc[90:]
    X_train_before = X_train.copy()
    y_train_before = y_train.copy()
    X_test_before = X_test.copy()

    model = AutoML(
        results_path=str(tmp_path / "automl"),
        algorithms=["Decision Tree"],
        explain_level=0,
        train_ensemble=False,
        verbose=0,
        n_jobs=1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    pd.testing.assert_frame_equal(X_train, X_train_before)
    pd.testing.assert_series_equal(y_train, y_train_before)

    for predict in (model.predict, model.predict_proba, model.predict_all):
        predict(X_test)
        pd.testing.assert_frame_equal(X_test, X_test_before)
