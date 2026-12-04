import unittest

import numpy as np
import pandas as pd
import pytest

from supervised.utils.shap import PlotSHAP


class PlotSHAPTest(unittest.TestCase):
    def test_get_sample_data_larger_1k(self):
        """Get sample when data is larger than 1k"""
        X = pd.DataFrame(np.random.uniform(size=(5763, 31)))
        y = pd.Series(np.random.randint(0, 2, size=(5763,)))

        X_, y_ = PlotSHAP.get_sample(X, y)

        self.assertEqual(X_.shape[0], 1000)
        self.assertEqual(y_.shape[0], 1000)

    def test_get_sample_data_smaller_1k(self):
        """Get sample when data is smaller than 1k"""
        SAMPLES = 100
        X = pd.DataFrame(np.random.uniform(size=(SAMPLES, 31)))
        y = pd.Series(np.random.randint(0, 2, size=(SAMPLES,)))

        X_, y_ = PlotSHAP.get_sample(X, y)

        self.assertEqual(X_.shape[0], SAMPLES)
        self.assertEqual(y_.shape[0], SAMPLES)


def _summary_data():
    X = pd.DataFrame(np.arange(36).reshape(12, 3), columns=["a", "b", "c"])
    values = np.tile([0.1, -0.5, 0.3], (12, 1))
    return X, values


@pytest.mark.parametrize("multiclass", [False, True])
def test_summary_owns_figure_and_preserves_importances(tmp_path, monkeypatch, multiclass):
    # Exercise SHAP's real rendering, including its stacked multiclass bars.
    pytest.importorskip("shap")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    X, values = _summary_data()
    shap_values = [values, values * 2, values * 3] if multiclass else values
    classes = ["first", "second", "third"] if multiclass else None
    expected = np.abs(values).mean(axis=0) * (6 if multiclass else 1)
    previous, ax = plt.subplots()
    ax.barh([0, 1], [99, 88])
    ax.set_title("Unrelated plot")
    open_figures = set(plt.get_fignums())
    saved_figures = []
    savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        saved_figures.append(figure)
        return savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    try:
        for name in ["first_call", "second_call"]:
            plt.figure(previous.number)
            PlotSHAP.summary(shap_values, X, tmp_path, name, classes)
            rendered = saved_figures[-1]
            assert rendered is not previous
            assert len(rendered.axes) == 1
            assert len(rendered.axes[0].patches) == (9 if multiclass else 3)
            assert set(plt.get_fignums()) == open_figures
            assert ax.get_title() == "Unrelated plot"
            assert [bar.get_width() for bar in ax.patches] == [99, 88]
            assert (tmp_path / f"{name}_shap_summary.png").stat().st_size > 0
            importance = pd.read_csv(tmp_path / f"{name}_shap_importance.csv")
            np.testing.assert_allclose(
                importance.set_index("feature").loc[X.columns, "shap_importance"],
                expected,
            )
        assert saved_figures[0] is not saved_figures[1]
    finally:
        for figure in saved_figures + [previous]:
            plt.close(figure)


@pytest.mark.parametrize("failure", ["plot", "save"])
def test_summary_closes_own_figure_on_error(tmp_path, monkeypatch, failure):
    shap = pytest.importorskip("shap")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    X, values = _summary_data()
    previous, ax = plt.subplots()
    ax.plot([0, 1], [1, 0])
    open_figures = set(plt.get_fignums())

    def fail(*args, **kwargs):
        raise RuntimeError("plotting failed")

    if failure == "plot":
        monkeypatch.setattr(shap, "summary_plot", fail)
    else:
        monkeypatch.setattr(Figure, "savefig", fail)
    try:
        with pytest.raises(RuntimeError, match="plotting failed"):
            PlotSHAP.summary(values, X, tmp_path, "failed", None)
        assert set(plt.get_fignums()) == open_figures
        assert len(ax.lines) == 1
        assert not ax.patches
    finally:
        for number in set(plt.get_fignums()) - open_figures:
            plt.close(number)
        plt.close(previous)
