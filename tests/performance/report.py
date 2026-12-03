"""Rebuild reports from complete or interrupted runs without rerunning training."""

import argparse
import bisect
import collections
import csv
import json
from pathlib import Path
import statistics


def read_lines(path):
    if not path.exists():
        return []
    values = []
    for line in path.read_text().splitlines():
        try:
            values.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # Last write can be interrupted by the supervisor.
    return values


def stage_stats(events, resources):
    starts = {e["id"]: e for e in events if e["event"] == "start"}
    grouped = collections.defaultdict(
        lambda: dict(
            calls=0, seconds=0, self_seconds=0, peak_tree_rss=0, peak_worker_rss=0
        )
    )
    times = [r["t"] for r in resources]
    spans = []
    for event in events:
        if event["event"] != "end" or event["id"] not in starts:
            continue
        start = starts[event["id"]]
        selection = resources[
            bisect.bisect_left(times, start["t"]) : bisect.bisect_right(
                times, event["t"]
            )
        ]
        peak = max((r["rss"] for r in selection), default=0)
        row = grouped[event["stage"]]
        row["calls"] += 1
        row["seconds"] += event["seconds"]
        row["self_seconds"] += event["self_seconds"]
        row["peak_tree_rss"] = max(row["peak_tree_rss"], peak)
        row["peak_worker_rss"] = max(row["peak_worker_rss"], start["rss"], event["rss"])
        spans.append(
            {
                **event,
                "start_t": start["t"],
                "start_rss": start["rss"],
                "peak_tree_rss": peak,
            }
        )
    completed = {e["id"] for e in events if e["event"] == "end"}
    unfinished = [e for e in starts.values() if e["id"] not in completed]
    return dict(grouped), spans, unfinished


def report(root):
    rows, details = [], []
    for directory in sorted(root.glob("case_*")):
        case = json.loads((directory / "case.json").read_text())
        summary_path = directory / "summary.json"
        summary = (
            json.loads(summary_path.read_text())
            if summary_path.exists()
            else {"status": "interrupted"}
        )
        resources = read_lines(directory / "resources.jsonl")
        events = read_lines(directory / "events.jsonl")
        stages, spans, unfinished = stage_stats(events, resources)
        peak_sample = max(resources, key=lambda r: r["rss"], default=None)
        active = []
        if peak_sample:
            ends = {e["id"]: e["t"] for e in events if e["event"] == "end"}
            active = [
                e
                for e in events
                if e["event"] == "start"
                and e["t"] <= peak_sample["t"] <= ends.get(e["id"], float("inf"))
            ]
        fits = [s for s in spans if s["stage"] == "fit"]
        fit_samples = [
            r for r in resources if any(s["start_t"] <= r["t"] <= s["t"] for s in fits)
        ]
        peak_fit_worker = max((r.get("worker_rss", 0) for r in fit_samples), default=0)
        completed_fits = summary.get("worker", {}).get("fits", [])
        quality = completed_fits[-1].get("quality", {}) if completed_fits else {}
        fit_events = [
            e for e in events if any(s["start_t"] <= e["t"] <= s["t"] for s in fits)
        ]
        fit_stages, _, _ = stage_stats(fit_events, resources)
        row = dict(
            case=directory.name,
            task=case["task"],
            rows=case["rows"],
            features=case["features"],
            algorithm=case.get("algorithm", "auto"),
            mode=case.get("mode", "Explain"),
            repeat=case.get("repeat", 0),
            status=summary["status"],
            budget_limited=summary.get("budget_limited", False),
            metric=next(iter(quality), None),
            holdout_score=next(iter(quality.values()), None),
            trained_models=sum(len(f.get("models", [])) for f in completed_fits),
            wall_seconds=summary.get("wall_seconds"),
            fit_seconds=sum(s["seconds"] for s in fits) if fits else None,
            peak_tree_rss_gib=summary.get("peak_tree_rss", 0) / 1024**3,
            pre_fit_worker_rss_gib=fits[0]["start_rss"] / 1024**3 if fits else None,
            fit_peak_worker_rss_gib=(
                peak_fit_worker / 1024**3 if peak_fit_worker else None
            ),
            fit_worker_rss_increase_gib=(
                max(0, peak_fit_worker - fits[0]["start_rss"]) / 1024**3
                if peak_fit_worker and fits
                else None
            ),
            peak_stage=active[-1]["stage"] if active else "unknown",
        )
        rows.append(row)
        evidence = dict(
            stages=stages,
            fit_stages=fit_stages,
            unfinished=unfinished,
            peak_active_spans=active,
            fit_spans=fits,
            lifecycle=[
                s
                for s in spans
                if s["stage"]
                in ("repeat_prediction", "cleanup", "release_before_reload")
            ],
        )
        (directory / "stages.json").write_text(json.dumps(evidence, indent=2))
        details.append((directory, fit_stages or stages, resources))
    if not rows:
        return
    with open(root / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# AutoML performance and stability results",
        "",
        "RSS is sampled over the worker process tree and can double-count shared pages. "
        "PSS is recorded less frequently in resources.jsonl. Stage peaks show resident memory during a stage, not allocation ownership. "
        "Unfinished spans are excluded from completed timings. Dataset generation and imports are outside fit timing.",
        "",
        "| Case | Task | Shape | Algorithm / mode | Status | Fit seconds | Peak RSS GiB | Holdout metric |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        duration = (
            f"{row['fit_seconds']:.2f}" if row["fit_seconds"] is not None else "—"
        )
        lines.append(
            f"| {row['case']} | {row['task']} | {row['rows']} × {row['features']} | "
            f"{row['algorithm']} / {row['mode']} | {row['status']} | {duration} | {row['peak_tree_rss_gib']:.3f} | "
            + (
                f"{row['metric']} {row['holdout_score']:.5f} |"
                if row["metric"]
                else "— |"
            )
        )
    groups = collections.defaultdict(list)
    case_lookup = {
        d.name: json.loads((d / "case.json").read_text()) for d, _, _ in details
    }
    for row in rows:
        if row["status"] == "success":
            comparison = {
                k: v for k, v in case_lookup[row["case"]].items() if k != "repeat"
            }
            groups[json.dumps(comparison, sort_keys=True)].append(row)
    lines += ["", "## Repeated successful runs", ""]
    for key, group in groups.items():
        values = [r["fit_seconds"] for r in group if r["fit_seconds"] is not None]
        if len(values) > 1:
            label = {
                k: group[0][k]
                for k in ("task", "rows", "features", "algorithm", "mode")
            }
            lines.append(
                f"- {label}: n={len(values)}, median fit {statistics.median(values):.2f}s, range {min(values):.2f}–{max(values):.2f}s."
            )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for directory, stages, resources in details:
        lines += [
            "",
            f"## {directory.name}: largest exclusive wall times during fit",
            "",
            "Exclusive time subtracts instrumented child spans; native work stays attributed to its calling method.",
            "",
            "| Stage | Calls | Exclusive seconds | Inclusive seconds |",
            "|---|---:|---:|---:|",
        ]
        for name, stage in sorted(
            stages.items(), key=lambda item: item[1]["self_seconds"], reverse=True
        )[:10]:
            lines.append(
                f"| `{name}` | {stage['calls']} | {stage['self_seconds']:.3f} | {stage['seconds']:.3f} |"
            )
        if resources:
            if (directory / "memory.png").exists() and (
                directory / "memory.png"
            ).stat().st_mtime >= (directory / "resources.jsonl").stat().st_mtime:
                lines += ["", f"![RAM timeline]({directory.name}/memory.png)"]
                continue
            fig, ax = plt.subplots(figsize=(9, 3))
            first = resources[0]["t"]
            ax.plot(
                [r["t"] - first for r in resources],
                [r["rss"] / 1024**3 for r in resources],
                label="Tree RSS",
            )
            proportional = [r for r in resources if r.get("pss") is not None]
            if proportional:
                ax.plot(
                    [r["t"] - first for r in proportional],
                    [r["pss"] / 1024**3 for r in proportional],
                    label="Tree PSS",
                )
            ax.set(
                xlabel="Seconds since worker launch", ylabel="GiB", title=directory.name
            )
            ax.legend()
            fig.tight_layout()
            fig.savefig(directory / "memory.png", dpi=130)
            plt.close(fig)
            lines += ["", f"![RAM timeline]({directory.name}/memory.png)"]
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
