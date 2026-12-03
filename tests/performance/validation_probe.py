"""Isolate validation allocation from metadata and training (opt-in benchmark)."""

import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from supervised.utils.utils import Store, dump_data
from supervised.validation.validator_custom import CustomValidator
from supervised.validation.validator_kfold import KFoldValidator
from supervised.validation.validator_split import SplitValidator


def run(case, out, recorder, X, y):
    store = Store()
    params = {
        "results_path": str(out),
        "train_ratio": 0.8,
        "shuffle": True,
        "stratify": False,
        "random_seed": case["seed"],
        "k_folds": 5,
    }
    for name, frame in (("X", X), ("y", pd.DataFrame({"target": y}))):
        params[name + "_path"] = str(out / (name + ".data"))
        dump_data(params[name + "_path"], frame, store=store)
    kind = case.get("validation_kind", "split")
    if kind == "custom":
        params["cv_path"] = str(out / "cv.joblib")
        joblib.dump(
            list(KFold(5, shuffle=True, random_state=case["seed"]).split(y)),
            params["cv_path"],
        )
    cls = {"split": SplitValidator, "kfold": KFoldValidator, "custom": CustomValidator}[
        kind
    ]
    with recorder.span("validation_setup"):
        validator = cls(params, data_store=store)
    with recorder.span("validation_split"):
        train, valid = validator.get_split(0)
    with recorder.span("validation_check"):
        # Hash all selected values one column at a time, without allocating another
        # complete frame. Include indices and target to detect ordering/alignment.
        digests = []
        for data in (train, valid):
            digest = hashlib.sha256()
            digest.update(np.asarray(data["X"].index, dtype=np.int64).tobytes())
            digest.update(data["y"].to_numpy().tobytes())
            for name in X.columns:
                digest.update(data["X"][name].to_numpy().tobytes())
            digests.append(digest.hexdigest())
        original = X.iloc[0, 0]
        selected_index = train["X"].index[0]
        original_selected = X.loc[selected_index].iloc[0]
        train["X"].iloc[0, 0] = -999
        assert X.iloc[0, 0] == original
        assert X.loc[selected_index].iloc[0] == original_selected
    store.clear()
    return {
        "status": "success",
        "validation_only": True,
        "validation_kind": kind,
        "split_hashes": digests,
        "split_rows": [len(train["X"]), len(valid["X"])],
        "retained_store_entries": len(store),
    }
