---
title: "Train Machine Learning Models with IP Addresses"
description: "Pass raw IPv4 and IPv6 addresses to MLJAR AutoML. See verified 1.4.0 feature transformations, predictions, and saved-model reload behavior."
---

# Train with IP addresses

Pass IPv4 and IPv6 strings directly to `AutoML.fit()`. AutoML recognizes the
addresses, turns their components into numeric features, and saves that
transformation with the model. You still pass raw strings when predicting.

This small example uses invented labels based on address components. It teaches
preprocessing and model persistence; it does not measure performance on real
network traffic or detect malicious addresses.

## Run the example

Install into a fresh environment using [the installation guide](../install.md):

```bash
python -m pip install "mljar-supervised==1.4.0"
python binary_classifier_ip_addresses.py --results-path AutoML_IP
```

Download the [complete script](../assets/ip-addresses/binary_classifier_ip_addresses.py).
It uses one CPU thread, no GPU, and a 30-second training budget. Use a new results
directory for training. The script checks labels and probabilities again in a
fresh Python process after loading the saved model.

The main steps below use the same data and training configuration as the script:

<!-- ip-code:start -->
```python
from pathlib import Path
import pandas as pd
from supervised import AutoML

results_path = Path("AutoML_IP")

# Synthetic labels depend on address components, purely for demonstration.
rows = 128
X = pd.DataFrame(
    {
        "client_ip": [
            f"192.0.2.{i}" if i % 2 == 0 else f"2001:db8::{i:x}"
            for i in range(1, rows + 1)
        ],
        "request_count": [(i * 7) % 50 + 1 for i in range(1, rows + 1)],
    }
)
y = pd.Series([int(i > rows // 2) for i in range(1, rows + 1)])
X.loc[[9, 89], "client_ip"] = None

automl = AutoML(
    results_path=str(results_path),
    algorithms=["Decision Tree"],
    total_time_limit=30,
    train_ensemble=False,
    stack_models=False,
    golden_features=False,
    features_selection=False,
    kmeans_features=False,
    start_random_models=1,
    hill_climbing_steps=0,
    explain_level=0,
    n_jobs=1,
    verbose=0,
)
automl.fit(X.copy(), y.copy())

new_data = pd.DataFrame(
    {
        "client_ip": ["192.0.2.200", "2001:db8::c8", None],
        "request_count": [12, 7, 3],
    }
)
print(automl.predict(new_data.copy()))
```
<!-- ip-code:end -->

The data contain **128 rows** with two inputs: `client_ip` and `request_count`.
The target is 1 for row numbers above 64 and 0 otherwise. Two IP values are
missing. The target is passed separately as `y`, not included in the inputs.

This uses the default **Explain** mode and one shuffled, stratified 75%/25%
validation split: **96 fitting rows and 32 validation rows**. The three prediction
examples are new inputs, not an independently labeled test set. No test accuracy
is claimed.

## Recorded predictions

<!-- ip-results:start -->
Recorded on **2026-12-03**, using released **MLJAR AutoML 1.4.0** and Python **3.11.10** on Linux.

| client_ip | request_count | Predicted class | probability_1 |
| --- | ---: | ---: | ---: |
| `192.0.2.200` | 12 | 1 | 1.0000 |
| `2001:db8::c8` | 7 | 1 | 1.0000 |
| `<missing>` | 3 | 1 | 0.5000 |

All three labels and probabilities matched after fresh-process reload. The saved feature values, fitting split, unchanged model files and input edge cases also passed the audit. [Measurement record](../assets/ip-addresses/evidence.json) · [Raw output](../assets/ip-addresses/run-output.txt).
<!-- ip-results:end -->

`probability_1` is the predicted probability for class 1. `predict()` turns
probabilities into labels using a threshold chosen from validation data. These
outputs belong to this toy model; even a probability of 1.0 does not establish
certainty on new real-world data.

`<missing>` is only a display label. The actual input contains `None` or a pandas
missing value, not that literal string.

## What reaches the model?

An IP column can produce up to **14 numeric features**:

| Feature group | Count | Values |
| --- | ---: | --- |
| Address version | 1 | 4 for IPv4, 6 for IPv6, 0 for missing |
| IPv4 components | 4 | Four decimal numbers from 0 to 255 |
| IPv6 components | 8 | Eight expanded groups, converted from hexadecimal to decimal |
| Missing indicator | 1 | 1 for missing, otherwise 0 |

For IPv6, `::` expands to zero groups. For example, `2001:db8::c8` contains the
decimal values **8193**, **3512**, and **200**. IPv4 components are zero for IPv6
addresses, and vice versa. A missing address has zero components and a missing
indicator of 1.

The original string column is removed. Generated features that are constant
in the learner's **fitting rows** are also removed. In this recorded run, six IP
features are always zero, leaving **8 IP features**. Together with the unchanged
`request_count`, that gives **9 model inputs**.

These are the actual values recovered from the saved preprocessing pipeline.
The table is transposed: each row is one numeric feature, not a list stored in a
cell. Feature suffixes number components from left to right.

<!-- ip-features:start -->
| Model input column | IPv4: `192.0.2.200` | IPv6: `2001:db8::c8` | Missing IP |
| --- | ---: | ---: | ---: |
| `request_count` | 12 | 7 | 3 |
| `client_ip_IP_Version` | 4 | 6 | 0 |
| `client_ip_IP_IPv4_1` | 192 | 0 | 0 |
| `client_ip_IP_IPv4_3` | 2 | 0 | 0 |
| `client_ip_IP_IPv4_4` | 200 | 0 | 0 |
| `client_ip_IP_IPv6_1` | 0 | 8193 | 0 |
| `client_ip_IP_IPv6_2` | 0 | 3512 | 0 |
| `client_ip_IP_IPv6_8` | 0 | 200 | 0 |
| `client_ip_IP_Missing` | 0 | 0 | 1 |
<!-- ip-features:end -->

`client_ip_IP_IPv4_2` and `client_ip_IP_IPv6_3` through
`client_ip_IP_IPv6_7` were omitted because they were constant. The Decision Tree
uses the remaining numbers directly. Algorithms that need scaling learn it
from their fitting data.

### New inputs reuse the saved columns

Each learner saves the columns chosen from its own fitting data. Validation,
prediction and reload reuse that same set. A new prediction batch cannot add
columns that were dropped or remove retained columns that happen to be constant
in the batch.

For example, fitting the IP transformer on only `192.0.2.1`, `192.0.2.2` and
`192.0.2.3` keeps just `client_ip_IP_IPv4_4`. The version, other components and
missing indicator are all constant and are dropped. A later IPv6 or missing
address is accepted, but both have zero in that one retained column. The model
cannot distinguish them using this IP feature alone.

## Reload without training

Keep the entire `AutoML_IP` directory. Load it in another Python process and
pass the same input column names:

```python
from supervised import AutoML

restored = AutoML(results_path="AutoML_IP")
predictions = restored.predict(new_data.copy())
probabilities = restored.predict_proba(new_data.copy())[:, 1]
```

To repeat the script's three-row prediction and reload check on a completed run:

```bash
python binary_classifier_ip_addresses.py --results-path AutoML_IP --evaluate-only
```

The script saves inputs, predictions, reload outputs and environment details in
`AutoML_IP/example/`. Evaluation-only mode does not call `fit()`.

## Supported inputs

- Every non-missing value in a detected training IP column must be a valid plain
  IPv4 or IPv6 string. Mixed IP/non-IP columns use categorical or text handling.
- Surrounding whitespace is ignored. Equivalent IPv6 spellings produce the same
  numeric values.
- Explicit pandas `category` columns keep categorical handling. Use
  `X["client_ip"] = X["client_ip"].astype("category")` to request that behavior.
- Once a column is detected as IP, malformed prediction values raise an error
  identifying the column and row. They are not silently treated as missing.
- CIDR notation, addresses with ports, and IPv6 zone identifiers are not supported.
- Empty or constant input columns can be removed before IP expansion, just like
  other empty or constant features.

See [Preprocessing](../features/preprocessing.md#ip-address-features) for the
reference and [Save and Load models](../features/save-and-load-models.md) for
model persistence.
