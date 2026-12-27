import builtins
import io
import os
from pathlib import Path

import pandas as pd
import pytest
from IPython.display import HTML
from sklearn.tree import DecisionTreeClassifier

from supervised import AutoML
from supervised.algorithms.decision_tree import save_rules
from supervised.utils.additional_metrics import AdditionalMetrics


def _force_cp1252_default_open(monkeypatch, target_dir: Path):
    """Force text-mode open() calls under target_dir without encoding to use cp1252."""
    real_open = builtins.open
    root = target_dir.resolve()

    def cp1252_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if (
            "b" not in mode
            and encoding is None
            and isinstance(file, (str, os.PathLike))
        ):
            try:
                if Path(file).resolve().is_relative_to(root):
                    encoding = "cp1252"
            except OSError:
                pass
        return real_open(file, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", cp1252_open)


def test_md_to_html_and_report_utf8_chinese(tmp_path, monkeypatch):
    # Characters include UTF-8 bytes undefined in cp1252 (e.g. 0x81 in 特, 0x8f in 变).
    main_text = "# 报告\n\n变量一 特征二 甲 乙\n\n[1_DecisionTree](1_DecisionTree/README.md)\n"
    model_text = "# 模型报告\n\n特征一 变量一 甲 乙\n\n[<< Go back](../README.md)\n"

    (tmp_path / "params.json").write_text("{}", encoding="utf-8")
    (tmp_path / "README.md").write_text(main_text, encoding="utf-8")
    model_dir = tmp_path / "1_DecisionTree"
    model_dir.mkdir()
    (model_dir / "README.md").write_text(model_text, encoding="utf-8")

    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    _force_cp1252_default_open(monkeypatch, tmp_path)

    automl = AutoML(results_path=str(tmp_path))
    automl._results_path = str(tmp_path)

    section_html = automl._md_to_html(
        str(tmp_path / "README.md"),
        f"automl-report-main-{automl._id}",
        str(tmp_path),
    )
    for token in ("报告", "变量一", "特征二", "甲", "乙"):
        assert token in section_html

    first_report = automl.report()
    assert isinstance(first_report, HTML)

    html_path = tmp_path / "README.html"
    raw_html = html_path.read_text(encoding="utf-8")
    assert first_report.data == raw_html
    for token in ("报告", "模型报告", "变量一", "特征一", "特征二", "甲", "乙"):
        assert token in raw_html

    # Second call exercises cached HTML re-read in _report() and _show_report().
    def fail_md_to_html(*args, **kwargs):
        pytest.fail("Cached HTML report should not reconvert Markdown")

    monkeypatch.setattr(automl, "_md_to_html", fail_md_to_html)
    second_report = automl.report()
    assert isinstance(second_report, HTML)
    assert second_report.data == raw_html


def test_decision_tree_rules_utf8(tmp_path, monkeypatch):
    _force_cp1252_default_open(monkeypatch, tmp_path)

    clf = DecisionTreeClassifier(max_depth=2, random_state=42).fit(
        [[1, 10], [2, 9], [3, 8], [4, 7]], [0, 0, 1, 1]
    )
    save_rules(clf, ["变量一", "特征二"], ["甲", "乙"], str(tmp_path), "learner_fold_0")

    rules_path = tmp_path / "learner_fold_0_rules.txt"
    rules_text = rules_path.read_text(encoding="utf-8")
    assert rules_text.strip()
    assert "甲" in rules_text
    assert "乙" in rules_text
    assert "变量一" in rules_text or "特征二" in rules_text

    (tmp_path / "learner_fold_0_tree.svg").write_text("<svg></svg>", encoding="utf-8")
    buf = io.StringIO()
    AdditionalMetrics.add_tree_viz(buf, str(tmp_path), fold_cnt=1, repeat_cnt=1)
    viz_md = buf.getvalue()
    assert "甲" in viz_md
    assert "乙" in viz_md
    assert "变量一" in viz_md or "特征二" in viz_md


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font:UserWarning")
def test_automl_fit_and_report_with_chinese_names(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    _force_cp1252_default_open(monkeypatch, tmp_path)

    X = pd.DataFrame(
        {
            "变量一": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3,
            "特征二": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1] * 3,
        }
    )
    y = pd.Series(
        ["甲", "乙", "甲", "乙", "甲", "乙", "甲", "乙", "甲", "乙"] * 3,
        name="目标",
    )

    automl = AutoML(
        results_path=str(tmp_path),
        mode="Explain",
        algorithms=["Decision Tree"],
        train_ensemble=False,
        n_jobs=1,
        random_state=42,
        verbose=0,
    )
    automl.fit(X, y)

    rules_path = tmp_path / "1_DecisionTree" / "learner_fold_0_rules.txt"
    rules_text = rules_path.read_text(encoding="utf-8")
    assert rules_text.strip()
    assert "变量一" in rules_text or "特征二" in rules_text
    assert "甲" in rules_text and "乙" in rules_text

    first_report = automl.report()
    html_path = tmp_path / "README.html"
    html_content = html_path.read_text(encoding="utf-8")
    assert first_report.data == html_content
    assert "甲" in html_content
    assert "乙" in html_content
    # Rules are only embedded into README.md when a *_tree.svg plot is also produced.
    if (tmp_path / "1_DecisionTree" / "learner_fold_0_tree.svg").exists():
        assert "变量一" in html_content or "特征二" in html_content

    # Cached report re-read path.
    second_report = automl.report()
    assert second_report.data == html_content
