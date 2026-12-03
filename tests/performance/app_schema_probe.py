"""Paired exact-schema timing probe; run separately from model benchmarks.

python -m tests.performance.app_schema_probe --output /tmp/schema-probe \
    --rows 10000 400000 --features 1000 --repeats 3

Rows here are the actual schema input, without an external holdout. The reference
is frozen before the app-schema optimization; this is not the original fit baseline.
"""

import argparse
import cProfile
import gc
import hashlib
import inspect
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from supervised.apps import metadata
from tests.tests_automl import _app_metadata_reference as reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[10000, 400000])
    parser.add_argument("--features", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    modules = [("before", reference), ("after", metadata)]
    manifest = dict(
        rows=args.rows,
        features=args.features,
        repeats=args.repeats,
        seed=42,
        numpy=np.__version__,
        pandas=pd.__version__,
        sources={
            name: hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
            for name, module in modules
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    results = []
    for rows in args.rows:
        X = pd.DataFrame(
            np.random.default_rng(42).normal(size=(rows, args.features)),
            columns=[str(i) for i in range(args.features)],
        )
        automl = SimpleNamespace(_data_info={"columns": list(X), "columns_info": {}})
        for rep in range(args.repeats):
            schemas, timings = {}, {}
            for name, module in modules if rep % 2 == 0 else modules[::-1]:
                start = time.perf_counter()
                schemas[name] = module._build_feature_schema(automl, X)
                timings[name] = time.perf_counter() - start
                print(rows, rep, name, timings[name], flush=True)
            assert schemas["before"] == schemas["after"]
            results.append(
                dict(
                    rows=rows,
                    features=args.features,
                    repeat=rep,
                    seconds=timings,
                    schema_exact=True,
                )
            )
            (args.output / "comparison.json").write_text(json.dumps(results, indent=2))
        if rows <= 10000:
            for name, module in modules:
                profiler = cProfile.Profile()
                profiler.runcall(module._build_feature_schema, automl, X)
                profiler.dump_stats(str(args.output / f"{rows}-{name}.prof"))
        del X
        gc.collect()


if __name__ == "__main__":
    main()
