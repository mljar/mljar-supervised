"""Opt-in isolated metadata benchmarks; rows are actual input rows (no holdout).

Run with --config and --output. Future implementations can supply a compatible
DataInfo.compute callable using --implementation module:qualified_name and compare
saved outputs using --compare-to. No benchmark is launched by pytest.
"""

import argparse
import cProfile
import csv
import gc
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace

from tests.performance import runner
from tests.performance.instrumentation import Recorder

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMPLEMENTATION = "supervised.tuner.data_info:DataInfo.compute"


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def resolve(spec):
    module, name = spec.split(":", 1)
    obj = importlib.import_module(module)
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def dataset(case):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(case["seed"])
    values = np.empty(
        (case["rows"], case["features"]), dtype=case["dtype"], order=case["order"]
    )
    # The same row-wise RNG recipe is used for C and F layouts.
    for start in range(0, len(values), 4096):
        values[start : start + 4096] = rng.standard_normal(
            (min(4096, len(values) - start), values.shape[1])
        )
    X = pd.DataFrame(
        values, columns=[f"feature_{i}" for i in range(values.shape[1])], copy=False
    )
    y = values[:, 0].astype("float64") + rng.normal(scale=0.5, size=len(values))
    task = case["task"]
    if task != "regression":
        classes = 2 if task == "binary_classification" else case.get("classes", 10)
        y = np.digitize(y, np.quantile(y, np.arange(1, classes) / classes))
    if case.get("missing", 0):
        for column in X:
            mask = rng.random(len(X)) < case["missing"]
            X.loc[mask, column] = np.nan
    if case.get("mixed"):
        if X.shape[1] < 10:
            raise ValueError("Mixed fixtures require at least ten features")
        n = len(X)
        X["feature_0"] = 7.0
        X["feature_1"] = np.nan
        X["feature_2"] = np.arange(n) % 2 == 0
        X["feature_3"] = pd.Categorical(
            np.array(["red", "blue", "green"])[np.arange(n) % 3]
        )
        X["feature_4"] = pd.Series(np.arange(n) % 7, dtype="Int64")
        X.loc[X.index[::11], "feature_4"] = pd.NA
        X["feature_5"] = pd.date_range("2020-01-01", periods=n, freq="min")
        X.loc[X.index[::13], "feature_5"] = pd.NaT
        X["feature_6"] = [f"unique example sentence {i}" for i in range(n)]
        X["feature_7"] = [f"category_{i%200}" for i in range(n)]
        X["feature_8"] = np.where(np.arange(n) % 2, "yes", "no")
        X.loc[X.index[::17], "feature_9"] = np.nan
    return X, pd.Series(y, name="target")


def fingerprint(X, y):
    """Exact numeric byte hashes; extension/object values use pandas hashing.

    Column-local buffers avoid allocating a complete numeric or object frame.
    The column order is canonical, independent of C/F input layout.
    """
    import numpy as np
    import pandas as pd

    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            [(str(c), str(X[c].dtype)) for c in X] + [(str(y.name), str(y.dtype))]
        ).encode()
    )
    digest.update(memoryview(pd.util.hash_pandas_object(X.index).to_numpy()).cast("B"))
    for series in [X[c] for c in X] + [y]:
        if isinstance(series.dtype, np.dtype) and series.dtype.kind in "biufcMm":
            values = np.ascontiguousarray(series.to_numpy(copy=False))
            digest.update(memoryview(values.view("uint8")))
        else:
            hashed = pd.util.hash_pandas_object(series, index=True).to_numpy()
            digest.update(memoryview(hashed).cast("B"))
    return digest.hexdigest()


def worker(case_path, out, implementation):
    import psutil
    from supervised.apps.metadata import _build_feature_schema
    from supervised.base_automl import BaseAutoML

    case = json.loads(case_path.read_text())
    recorder = Recorder(out / "events.jsonl")
    result = {"status": "error", "case": case, "implementation": implementation}
    profiler = cProfile.Profile() if case.get("profile") else None
    try:
        with recorder.span("dataset"):
            X, y = dataset(case)
        with recorder.span("input_fingerprint_before"):
            before = fingerprint(X, y)
        gc.collect()
        result["input"] = dict(
            rows=len(X),
            features=len(X.columns),
            hash=before,
            dtypes={str(c): str(X[c].dtype) for c in X},
            logical_bytes=int(
                X.memory_usage(deep=True).sum() + y.memory_usage(deep=True)
            ),
            rss_before=psutil.Process().memory_info().rss,
        )
        compute = resolve(implementation)
        if profiler:
            profiler.enable()
        started = time.perf_counter()
        with recorder.span("metadata_compute"):
            metadata = compute(X, y, case["task"])
        result["compute_seconds"] = time.perf_counter() - started
        model = SimpleNamespace(
            _data_info={"columns": list(X), "columns_info": metadata["columns_info"]}
        )
        started = time.perf_counter()
        with recorder.span("column_values"):
            columns_values = BaseAutoML._save_columns_values(
                model, X, metadata["columns_info"]
            )
        result["column_values_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        with recorder.span("app_schema"):
            schema = _build_feature_schema(
                model, X, columns_values, tolerate_errors=True
            )
        result["schema_seconds"] = time.perf_counter() - started
        if profiler:
            profiler.disable()
            profiler.dump_stats(str(out / "profile.pstats"))
        # Serialization and fingerprinting are outside measured computation.
        with recorder.span("save_outputs"):
            write(out / "metadata.json", metadata)
            write(out / "columns_values.json", columns_values)
            write(out / "schema.json", schema)
        with recorder.span("input_fingerprint_after"):
            after = fingerprint(X, y)
        result["input_unchanged"] = before == after
        assert result["input_unchanged"], "Metadata computation mutated inputs"
        result["output_hashes"] = {
            name: hashlib.sha256((out / name).read_bytes()).hexdigest()
            for name in ["metadata.json", "columns_values.json", "schema.json"]
        }
        result["status"] = "success"
    except BaseException as exc:
        import traceback

        result.update(
            exception=type(exc).__name__,
            message=str(exc),
            traceback=traceback.format_exc(),
        )
        traceback.print_exc()
    finally:
        if profiler:
            profiler.disable()
        result["worker_high_water_rss"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        write(out / "worker.json", result)
        recorder.close()
    return result["status"] == "success"


def expand(config):
    cases = []
    defaults = dict(
        seed=1234,
        dtype="float64",
        order="C",
        task="regression",
        timeout_seconds=600,
        memory_gib=24,
        sample_seconds=0.05,
    )
    defaults.update(config.get("defaults", {}))
    for group in config["groups"]:
        case = {**defaults, **group["case"]}
        for repeat in range(group.get("repeats", 3)):
            cases.append(dict(case, repeat=repeat))
    return cases


def phase_peaks(out):
    events = [
        json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()
    ]
    samples = [
        json.loads(line) for line in (out / "resources.jsonl").read_text().splitlines()
    ]
    starts = {e["id"]: e for e in events if e["event"] == "start"}
    result = {}
    for event in events:
        if event["event"] != "end" or event["stage"] not in [
            "metadata_compute",
            "column_values",
            "app_schema",
        ]:
            continue
        start = starts[event["id"]]
        rss = [s["rss"] for s in samples if start["t"] <= s["t"] <= event["t"]]
        result[event["stage"]] = max([start["rss"], event["rss"], *rss])
    return result


def report(out, comparisons):
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("case_*/summary.json"))]
    groups = {}
    for run in runs:
        c = run["case"]
        if c.get("profile") or run["status"] != "success":
            continue
        key = json.dumps({k: v for k, v in c.items() if k != "repeat"}, sort_keys=True)
        groups.setdefault(key, []).append(run)
    aggregate = []
    for key, rows in groups.items():
        item = dict(case=json.loads(key), repeats=len(rows))
        for metric in [
            "compute_seconds",
            "column_values_seconds",
            "schema_seconds",
            "worker_high_water_rss",
        ]:
            values = [r["worker"][metric] for r in rows]
            item[metric] = dict(
                median=statistics.median(values), min=min(values), max=max(values)
            )
        for stage in ["metadata_compute", "app_schema"]:
            item[stage + "_peak_rss"] = statistics.median(
                r["phase_peak_rss"][stage] for r in rows
            )
        assert len({r["worker"]["input"]["hash"] for r in rows}) == 1
        for name in ["metadata.json", "columns_values.json", "schema.json"]:
            assert len({r["worker"]["output_hashes"][name] for r in rows}) == 1, name
        item["outputs_reproducible"] = True
        aggregate.append(item)
    write(
        out / "report.json",
        dict(
            runs=len(runs),
            failures=sum(r["status"] != "success" for r in runs),
            groups=aggregate,
            comparisons=comparisons,
        ),
    )
    lines = [
        "# Metadata computation benchmark",
        "",
        "Rows are actual metadata inputs; no holdout or model training. Profiling runs are excluded from timings.",
        "",
        "| Dataset | Task | Repeats | Compute median (range), s | Schema median, s | Compute peak RSS, GiB |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in aggregate:
        c = r["case"]
        t = r["compute_seconds"]
        name = (
            f"{c['rows']:,} × {c['features']:,}, {c['order']}, {c['dtype']}"
            + (", mixed" if c.get("mixed") else "")
            + (", missing" if c.get("missing") else "")
        )
        lines.append(
            f"| {name} | {c['task']} | {r['repeats']} | {t['median']:.3f} ({t['min']:.3f}–{t['max']:.3f}) | {r['schema_seconds']['median']:.3f} | {r['metadata_compute_peak_rss']/2**30:.3f} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    with (out / "report.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "rows",
                "features",
                "order",
                "dtype",
                "task",
                "mixed",
                "missing",
                "repeats",
                "compute_median_seconds",
                "schema_median_seconds",
                "compute_peak_rss_bytes",
            ]
        )
        for r in aggregate:
            c = r["case"]
            writer.writerow(
                [
                    c["rows"],
                    c["features"],
                    c["order"],
                    c["dtype"],
                    c["task"],
                    c.get("mixed", False),
                    c.get("missing", 0),
                    r["repeats"],
                    r["compute_seconds"]["median"],
                    r["schema_seconds"]["median"],
                    r["metadata_compute_peak_rss"],
                ]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--implementation", default=DEFAULT_IMPLEMENTATION)
    parser.add_argument("--compare-to", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=ROOT,
        help="Library source root to snapshot; workers always run an isolated copy",
    )
    args = parser.parse_args()
    if args.worker:
        return 0 if worker(args.worker, args.output, args.implementation) else 1
    if args.config is None:
        parser.error("--config is required")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text())
    cases = expand(config)
    versions = {
        name: importlib.metadata.version(name)
        for name in ["numpy", "pandas", "scikit-learn", "psutil"]
    }
    source_root = args.source_root.resolve()
    runtime = out / "runtime"
    runtime.mkdir()
    for folder in ["supervised", "tests/performance"]:
        shutil.copytree(
            source_root / folder,
            runtime / folder,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    # Use this supervisor/worker harness with the selected fixed library version.
    shutil.copy(Path(__file__), runtime / "tests/performance/metadata_benchmark.py")
    shutil.copy(ROOT / "tests/__init__.py", runtime / "tests/__init__.py")
    shutil.copy(source_root / "requirements.txt", runtime / "requirements.txt")
    runner.ROOT = runtime
    sources = {
        str(p.relative_to(runtime)): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ["supervised", "tests/performance"]
        for p in (runtime / folder).rglob("*.py")
    }
    manifest = dict(
        baseline_id=out.name,
        implementation=args.implementation,
        source_root=str(source_root),
        isolated_runtime=str(runtime),
        config=config,
        cases=cases,
        versions=versions,
        python=sys.version,
        platform=platform.platform(),
        cpu_count=os.cpu_count(),
        thread_limit=config.get("threads", 2),
        source_hashes=sources,
        command=sys.argv,
        input_recipe="metadata_benchmark.dataset; seed saved per case; actual input rows, no holdout",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    write(out / "manifest.json", manifest)
    with tarfile.open(out / "runtime-source.tar.gz", "w:gz") as archive:
        for name in sources:
            archive.add(runtime / name, arcname=name)
        for name in [
            str(runtime / "requirements.txt"),
            (
                str(args.config.relative_to(ROOT))
                if args.config.is_absolute() and args.config.is_relative_to(ROOT)
                else str(args.config)
            ),
        ]:
            archive.add(name, arcname=Path(name).name)
    env = dict(
        os.environ,
        PYTHONPATH=str(runtime),
        OMP_NUM_THREADS=str(manifest["thread_limit"]),
        OPENBLAS_NUM_THREADS=str(manifest["thread_limit"]),
        MKL_NUM_THREADS=str(manifest["thread_limit"]),
    )
    comparisons = []
    try:
        for index, case in enumerate(cases):
            directory = out / f"case_{index:04}"
            directory.mkdir()
            write(directory / "case.json", case)
            print(index + 1, "/", len(cases), case, flush=True)
            supervised = runner.supervise(
                [
                    sys.executable,
                    "-m",
                    "tests.performance.metadata_benchmark",
                    "--worker",
                    str(directory / "case.json"),
                    "--output",
                    str(directory),
                    "--implementation",
                    args.implementation,
                ],
                directory,
                case,
                env,
            )
            result = (
                json.loads((directory / "worker.json").read_text())
                if (directory / "worker.json").exists()
                else {}
            )
            peaks = (
                phase_peaks(directory) if (directory / "events.jsonl").exists() else {}
            )
            summary = dict(case=case, worker=result, phase_peak_rss=peaks, **supervised)
            summary["status"] = (
                result.get("status", "error")
                if supervised["status"] == "completed"
                else supervised["status"]
            )
            if args.compare_to and summary["status"] == "success":
                old = args.compare_to / directory.name
                assert (
                    json.loads((old / "case.json").read_text()) == case
                ), "Comparison case configuration differs"
                a = json.loads((old / "worker.json").read_text())
                assert a["input"]["hash"] == result["input"]["hash"], "Inputs differ"
                equality = {
                    name: json.loads((old / name).read_text())
                    == json.loads((directory / name).read_text())
                    for name in ["metadata.json", "columns_values.json", "schema.json"]
                }
                comparisons.append(
                    dict(
                        case=directory.name,
                        outputs_exact=equality,
                        compute_ratio=result["compute_seconds"] / a["compute_seconds"],
                        schema_ratio=result["schema_seconds"] / a["schema_seconds"],
                    )
                )
                summary["comparison"] = comparisons[-1]
                if not all(equality.values()):
                    summary["status"] = "output_mismatch"
            write(directory / "summary.json", summary)
            report(out, comparisons)
            assert summary["status"] == "success", f"Case failed: {directory}"
            print(
                "success compute",
                round(result["compute_seconds"], 3),
                "schema",
                round(result["schema_seconds"], 3),
                flush=True,
            )
    finally:
        report(out, comparisons)
    for name, digest in sources.items():
        assert hashlib.sha256((runtime / name).read_bytes()).hexdigest() == digest, (
            "Source changed during benchmark: " + name
        )
    checksums = []
    for p in sorted(out.rglob("*")):
        if p.is_file():
            with p.open("rb") as stream:
                checksums.append(
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    + "  "
                    + str(p.relative_to(out))
                )
    (out / "baseline.sha256").write_text("\n".join(checksums) + "\n")
    print(out / "report.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
