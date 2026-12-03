"""Small infrastructure tests; no AutoML training or optional ML imports."""

import json
import os
from pathlib import Path
import sys
import time

import psutil
import pytest

from tests.performance.instrumentation import Recorder
from tests.performance.report import read_lines, stage_stats
from tests.performance.runner import expand, supervise


def test_nested_spans_account_for_children_and_exceptions(tmp_path):
    recorder = Recorder(tmp_path / "events.jsonl")
    with pytest.raises(ValueError):
        with recorder.span("parent"):
            with recorder.span("child"):
                raise ValueError("intentional")
    assert recorder.stack.get() == ()
    recorder.close()
    events = read_lines(tmp_path / "events.jsonl")
    child, parent = [e for e in events if e["event"] == "end"]
    assert parent["seconds"] == pytest.approx(parent["self_seconds"] + child["seconds"])
    assert child["parent_id"] == parent["id"]
    assert parent["error"] == child["error"] == "ValueError"


def test_wrappers_preserve_descriptors_and_restore_inheritance(tmp_path):
    class Base:
        def method(self, value):
            return value + 1

        @staticmethod
        def static(value):
            return value * 2

        @classmethod
        def class_method(cls):
            return cls.__name__

    class Child(Base):
        pass

    recorder = Recorder(tmp_path / "events.jsonl")
    for name in ("method", "static", "class_method"):
        recorder.wrap(Child, name)
    assert Child().method(2) == 3
    assert Child.static(3) == 6
    assert Child.class_method() == "Child"
    recorder.close()
    assert all(
        name not in Child.__dict__ for name in ("method", "static", "class_method")
    )


def test_matrix_and_paired_repeats():
    cases = expand(
        {
            "repeats": 3,
            "groups": [
                {
                    "case": {"task": "regression"},
                    "matrix": {"rows": [1000, 500000], "features": [20, 1000]},
                }
            ],
        }
    )
    assert len(cases) == 12
    assert {c["seed"] for c in cases} == {1234}
    assert cases[-1]["rows"] == 500000 and cases[-1]["features"] == 1000


def test_stage_peaks_and_truncated_events(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(dict(event="start", id=0, t=1, rss=10, stage="fit")),
                json.dumps(
                    dict(
                        event="end",
                        id=0,
                        t=3,
                        rss=15,
                        stage="fit",
                        seconds=2,
                        self_seconds=2,
                    )
                ),
                '{"event":',
            ]
        )
    )
    stages, spans, unfinished = stage_stats(
        read_lines(path), [dict(t=0, rss=100), dict(t=2, rss=20)]
    )
    assert stages["fit"]["peak_tree_rss"] == 20
    assert stages["fit"]["peak_worker_rss"] == 15
    assert not unfinished
    assert spans[0]["start_rss"] == 10


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
def test_timeout_preserves_logs_and_terminates_descendants(tmp_path):
    script = tmp_path / "sleeper.py"
    script.write_text(
        "import subprocess, sys, time\np = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nprint(p.pid, flush=True)\ntime.sleep(60)\n"
    )
    summary = supervise(
        [sys.executable, str(script)],
        tmp_path,
        dict(memory_gib=1, timeout_seconds=0.5, sample_seconds=0.02),
    )
    assert summary["status"] == "timeout"
    child_pid = int((tmp_path / "stdout.log").read_text())
    try:
        assert psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        pass
    assert read_lines(tmp_path / "resources.jsonl")


def test_memory_limit_and_crash_are_distinct(tmp_path):
    memory = tmp_path / "memory"
    memory.mkdir()
    result = supervise(
        [sys.executable, "-c", "import time; x=bytearray(32*1024**2); time.sleep(20)"],
        memory,
        dict(memory_gib=0.02, timeout_seconds=5, sample_seconds=0.01),
    )
    assert result["status"] == "memory_limit"
    crash = tmp_path / "crash"
    crash.mkdir()
    result = supervise(
        [sys.executable, "-c", "raise RuntimeError('intentional')"],
        crash,
        dict(memory_gib=1, timeout_seconds=5, sample_seconds=0.01),
    )
    assert result["status"] == "crash"
    assert "intentional" in (crash / "stderr.log").read_text()


def test_all_presets_expand_and_neural_network_is_not_excluded():
    from tests.performance.worker import options

    configs = Path(__file__).parent / "configs"
    expected = {
        "smoke": 3,
        "scaling-smoke": 3,
        "coverage": 30,
        "mode-smoke": 12,
        "baseline": 18,
        "algorithms": 360,
        "modes": 60,
        "stability": 8,
    }
    for name, count in expected.items():
        cases = expand(json.loads((configs / f"{name}.json").read_text()))
        assert len(cases) == count
    nn = expand(json.loads((configs / "coverage.json").read_text()))[8]
    assert nn["algorithm"] == "Neural Network"
    assert options(nn, Path("unused"))["n_jobs"] == nn["jobs"]


def test_dataset_is_reproducible_and_separates_holdout():
    import numpy as np
    import pandas as pd
    from tests.performance.worker import dataset

    for task in ("regression", "binary_classification", "multiclass_classification"):
        case = dict(
            rows=200, features=20, seed=1234, task=task, mixed=True, missing=0.1
        )
        train, test, y_train, y_test = dataset(case)
        again = dataset(case)
        pd.testing.assert_frame_equal(train, again[0])
        np.testing.assert_array_equal(y_train, again[2])
        assert len(train) == 160 and len(test) == 40
        assert not set(train.index) & set(test.index)
        assert train.isna().any().any()
        assert len(y_train) + len(y_test) == 200


def test_progress_reader_recovers_partial_line_and_parent_stage(tmp_path):
    from tests.performance.runner import ProgressReader

    path = tmp_path / "events.jsonl"
    parent = dict(event="start", id=0, stage="fit")
    child = dict(event="start", id=1, stage="train")
    path.write_text(json.dumps(parent) + "\n" + json.dumps(child))
    reader = ProgressReader(path)
    assert reader.read()["stage"] == "fit"
    with path.open("a") as f:
        f.write("\n")
    assert reader.read()["stage"] == "train"
    with path.open("a") as f:
        f.write(json.dumps(dict(event="end", id=1)) + "\n")
    assert reader.read()["stage"] == "fit"
    assert reader.read()["stage"] == "fit"
