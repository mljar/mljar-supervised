"""Sequential process supervisor. Usage: python -m tests.performance.runner --help."""

import argparse
import datetime
import itertools
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

import psutil

from tests.performance.worker import write_json

ROOT = Path(__file__).resolve().parents[2]
ALGORITHMS = [
    "Baseline",
    "Linear",
    "Decision Tree",
    "Random Forest",
    "Extra Trees",
    "LightGBM",
    "Xgboost",
    "CatBoost",
    "Neural Network",
    "Nearest Neighbors",
]
TASKS = ["regression", "binary_classification", "multiclass_classification"]


class ProgressReader:
    """Incrementally tail complete events without losing partially written lines."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.active = {}

    def read(self):
        if not self.path.exists():
            return {}
        with self.path.open() as stream:
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line.endswith("\n"):
                    break
                self.offset = stream.tell()
                event = json.loads(line)
                if event["event"] == "start":
                    self.active[event["id"]] = event
                else:
                    self.active.pop(event["id"], None)
        return next(reversed(self.active.values()), {})


def expand(config):
    defaults = dict(
        seed=1234,
        jobs=4,
        automl_seconds=120,
        timeout_seconds=180,
        memory_gib=16,
        sample_seconds=0.1,
        instrument=True,
        debug=True,
    )
    defaults.update(config.get("defaults", {}))
    cases = []
    for group in config["groups"]:
        matrix = group.get("matrix", {})
        keys = list(matrix)
        for values in itertools.product(*(matrix[k] for k in keys)):
            base = {**defaults, **group.get("case", {}), **dict(zip(keys, values))}
            for repeat in range(config.get("repeats", 1)):
                case = dict(base, repeat=repeat)
                # Identical data across algorithms/modes; repeats measure runtime variability.
                cases.append(case)
    return cases


def sample(pid, pss=False):
    try:
        parent = psutil.Process(pid)
        processes = [parent] + parent.children(recursive=True)
    except psutil.Error:
        processes = []
    row = dict(
        t=time.monotonic(),
        rss=0,
        worker_rss=0,
        pss=None,
        cpu_seconds=0,
        read_bytes=0,
        write_bytes=0,
        processes=0,
    )
    pss_sum, pss_valid = 0, True
    for proc in processes:
        try:
            resident = proc.memory_info().rss
            row["rss"] += resident
            if proc.pid == pid:
                row["worker_rss"] = resident
            cpu = proc.cpu_times()
            row["cpu_seconds"] += cpu.user + cpu.system
            row["processes"] += 1
            try:
                io = proc.io_counters()
                row["read_bytes"] += io.read_bytes
                row["write_bytes"] += io.write_bytes
            except (psutil.Error, AttributeError):
                pass
            if pss:
                try:
                    pss_sum += proc.memory_full_info().pss
                except (psutil.Error, AttributeError):
                    pss_valid = False
        except psutil.Error:
            pass
    if pss and pss_valid and row["processes"]:
        row["pss"] = pss_sum
    return row


def terminate(process):
    # Workers start a new session; kill its entire process group, even if leader exited.
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        try:
            descendants = psutil.Process(process.pid).children(recursive=True)
        except psutil.Error:
            descendants = []
        for child in descendants:
            try:
                child.kill()
            except psutil.Error:
                pass
        if process.poll() is None:
            process.kill()
    process.wait()


def supervise(command, out, case, env=None):
    start = time.monotonic()
    reason = None
    peak = 0
    progress = ProgressReader(out / "events.jsonl")
    last_heartbeat = start
    with open(out / "stdout.log", "w") as stdout, open(
        out / "stderr.log", "w"
    ) as stderr, open(out / "resources.jsonl", "w", buffering=1) as resources:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            count = 0
            while process.poll() is None:
                row = sample(process.pid, pss=count % 10 == 0)
                current = progress.read()
                row["current_stage"] = current.get("stage")
                row["model"] = current.get("model")
                row["fold"] = current.get("fold")
                resources.write(json.dumps(row) + "\n")
                peak = max(peak, row["rss"])
                if time.monotonic() - last_heartbeat >= 15:
                    print(
                        f"  {time.monotonic() - start:.0f}s: {row['current_stage'] or 'starting/finishing'}, "
                        f"model={row['model']}, fold={row['fold']}, RSS={row['rss'] / 1024**3:.2f} GiB",
                        flush=True,
                    )
                    last_heartbeat = time.monotonic()
                if row["rss"] > case["memory_gib"] * 1024**3:
                    reason = "memory_limit"
                elif time.monotonic() - start > case["timeout_seconds"]:
                    reason = "timeout"
                if reason:
                    break
                count += 1
                time.sleep(case["sample_seconds"])
        finally:
            terminate(process)
    return dict(
        status=reason or ("completed" if process.returncode == 0 else "crash"),
        returncode=process.returncode,
        wall_seconds=time.monotonic() - start,
        peak_tree_rss=peak,
    )


def run_case(case, out):
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "case.json", case)
    sources = list((ROOT / "supervised").rglob("*.py")) + list(
        (ROOT / "tests/performance").rglob("*.py")
    )
    write_json(
        out / "host_start.json",
        dict(
            available_memory=psutil.virtual_memory().available,
            load_average=os.getloadavg() if hasattr(os, "getloadavg") else None,
        ),
    )
    write_json(
        out / "source_hashes.json",
        {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
    )
    env = os.environ.copy()
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        env[variable] = str(case["jobs"])
    env.update(PYTHONHASHSEED=str(case["seed"]), MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    summary = supervise(
        [sys.executable, "-m", "tests.performance.worker", str(out / "case.json")],
        out,
        case,
        env,
    )
    worker = out / "worker_result.json"
    if worker.exists():
        summary["worker"] = json.loads(worker.read_text())
    if summary["status"] == "completed":
        summary["status"] = summary.get("worker", {}).get("status", "missing_result")
    logs = "\n".join(
        p.read_text(errors="replace")
        for p in (out / "stdout.log", out / "debug.log")
        if p.exists()
    )
    summary["budget_limited"] = any(
        phrase in logs
        for phrase in (
            "because of the time limit",
            "because of the time constraint",
            "time limit reached",
        )
    )
    if summary["status"] == "success" and summary["budget_limited"]:
        summary["status"] = "budget_limited"
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "configs/smoke.json"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="cProfile diagnostic run; not comparable with baseline",
    )
    parser.add_argument("--no-instrument", action="store_true")
    parser.add_argument("--no-debug", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    cases = expand(config)[args.offset :]
    if args.limit is not None:
        cases = cases[: args.limit]
    for case in cases:
        if args.profile:
            case["profile"] = True
        if args.no_instrument:
            case["instrument"] = False
        if args.no_debug:
            case["debug"] = False
        for name in (
            "jobs",
            "rows",
            "features",
            "timeout_seconds",
            "memory_gib",
            "sample_seconds",
        ):
            if case[name] <= 0:
                parser.error(f"{name} must be positive")
    if args.dry_run:
        print(json.dumps(cases, indent=2))
        return
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    out = (args.output or ROOT / "performance-results" / timestamp).resolve()
    out.mkdir(parents=True, exist_ok=False)

    def git(*command):
        return subprocess.check_output(["git", *command], cwd=ROOT, text=True).strip()

    write_json(
        out / "manifest.json",
        dict(
            config=config,
            cases=cases,
            python=sys.version,
            platform=platform.platform(),
            cpu_count=os.cpu_count(),
            memory_bytes=psutil.virtual_memory().total,
            revision=git("rev-parse", "HEAD"),
            git_status=git("status", "--short"),
        ),
    )
    from tests.performance.report import report

    try:
        for index, case in enumerate(cases, args.offset):
            print(
                f"[{index + 1}] {case['task']} {case['rows']}x{case['features']} "
                f"{case.get('algorithm', case.get('mode'))}",
                flush=True,
            )
            result = run_case(case, out / f"case_{index:04d}")
            print(
                f"  {result['status']}: {result['wall_seconds']:.1f}s, "
                f"peak RSS {result['peak_tree_rss'] / 1024**3:.2f} GiB",
                flush=True,
            )
            report(out)
    finally:
        report(out)
    print(f"Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
