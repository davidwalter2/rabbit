"""Check the model/unfolded error propagation and signed-bin plotting range."""

import importlib.util
from pathlib import Path

import hist
import matplotlib.pyplot as plt
import numpy as np
import pytest


@pytest.fixture(scope="module")
def plot():
    path = Path(__file__).resolve().parents[1] / "bin" / "rabbit_plot_hists.py"
    spec = importlib.util.spec_from_file_location("rabbit_plot_hists", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def hists():
    axis = hist.axis.Variable([0, 1, 3, 6], name="pt")
    model = hist.Hist(axis, storage=hist.storage.Weight())
    data = model.copy()
    model.view().value = [0.006, 0.02, 0.4]
    model.view().variance = [1e-8, 1e-6, 0.04]
    data.view().value = [0.003, -0.005, 0.0]
    data.view().variance = [1e-8, 1e-4, 0.01]
    return model, data


def test_unfolded_comparison(plot, hists):
    model, data = hists
    for unfolded_error, expected_std in [(True, [1 / 15, 8]), (False, [1 / 30, 0.2])]:
        ratio = plot.compare_to_unfolded(model, data, False, 1, unfolded_error=unfolded_error)
        np.testing.assert_allclose(ratio.values(), [2, -4, np.nan])
        np.testing.assert_allclose(np.sqrt(ratio.variances()), [*expected_std, np.nan])
        widths = model.axes[0].widths
        diff = plot.compare_to_unfolded(model, data, True, widths, unfolded_error=unfolded_error)
        np.testing.assert_allclose(diff.values(), (model.values() - data.values()) / widths)
        var = data.variances() if unfolded_error else model.variances()
        np.testing.assert_allclose(diff.variances(), var / widths**2)


def test_lower_panel_range_and_errorbars(plot, hists, monkeypatch):
    model, data = hists
    parser = plot.make_parser()
    flags = ["fit.hdf5", "--unfoldedXsec", "--ratioToData", "--noBinWidthNorm", "--noUncertainty"]
    assert parser.parse_args(flags).rrange == [0.9, 1.1]
    assert parser.parse_args(flags + ["--autoLowerRange", "--rrange", "-9", "9"]).rrange == [-9, 9]
    monkeypatch.setattr(plot.plot_tools, "save_pdf_and_png", lambda *args, **kw: None)
    monkeypatch.setattr(plot.output_tools, "write_index_and_log", lambda *args, **kw: None)
    try:
        plot.make_plot(
            data, model, [], model.axes, None, None, colors=[], labels=[],
            args=parser.parse_args(flags + ["--autoLowerRange"]),
            binwnorm=None, counts=False, chi2=[None, None], meta={"meta_info": {}},
        )
        lower = plt.gcf().axes[-1]
        low, high = lower.get_ylim()
        assert low < -12 and high > 4
        bars = next(c for c in lower.containers if hasattr(c, "has_yerr") and c.has_yerr)
        segments = bars.lines[2][-1].get_segments()
        np.testing.assert_allclose(segments[0][:, 1], [2 - 1 / 15, 2 + 1 / 15])
        np.testing.assert_allclose(segments[1][:, 1], [-12, 4])
        assert len(segments[2]) == 0
    finally:
        plt.close("all")


def test_labeled_open_bin_and_signed_axis(plot, monkeypatch):
    axis = hist.axis.Variable([0, 20, 40.5, np.inf], name="pt")
    spectrum = hist.Hist(axis, storage=hist.storage.Weight())
    spectrum.view(flow=True).value = [7, 200, 15, 0.06, 8]
    spectrum.view(flow=True).variance = [1, 9, 1, 0.01, 4]
    slots = plot.hist_in_bin_slots(spectrum, axis)
    np.testing.assert_array_equal(slots.axes[0].edges, np.arange(4))
    np.testing.assert_array_equal(slots.view(flow=True), spectrum.view(flow=True))
    assert plot.bin_labels(axis) == ["0–20", "20–40.5", "≥40.5"]

    args = plot.make_parser().parse_args([
        "fit.hdf5", "--binLabels", "--noBinWidthNorm", "--unfoldedXsec",
        "--symlogY", "0.05", "--noUncertainty", "--noLowerPanel",
    ])
    monkeypatch.setattr(plot.plot_tools, "save_pdf_and_png", lambda *a, **kw: None)
    monkeypatch.setattr(plot.output_tools, "write_index_and_log", lambda *a, **kw: None)
    try:
        plot.make_plot(
            spectrum, spectrum, [], spectrum.axes, None, None, colors=[], labels=[],
            args=args, binwnorm=None, counts=False, chi2=[None, None], meta={"meta_info": {}},
        )
        ax = plt.gca()
        assert ax.get_yscale() == "symlog"
        assert -1 < ax.get_ylim()[0] < -0.04 and ax.get_ylim()[1] > 203
        assert [t.get_text() for t in ax.get_xticklabels()] == plot.bin_labels(axis)
        np.testing.assert_allclose(ax.get_xticks(), [0.5, 1.5, 2.5])
    finally:
        plt.close("all")


@pytest.mark.parametrize("delta", [False, True])
def test_physical_widths_with_open_summary(plot, monkeypatch, delta):
    axis = hist.axis.Variable([0, 10, 12, np.inf], name="pt", underflow=False, overflow=False)
    model = hist.Hist(axis, storage=hist.storage.Weight())
    data = model.copy()
    data.values()[:] = [30, 8, 7]
    data.variances()[:] = [9, 4, 1]
    model.values()[:] = [15, 4, 14]
    model.variances()[:] = 0
    flags = ["fit.hdf5", "--unfoldedXsec", "--ratioToData", "--noUncertainty",
             "--openBinSummary"]
    flags += ["--diff", "--noBinWidthNorm"] if delta else ["pb"]
    args = plot.make_parser().parse_args(flags)
    monkeypatch.setattr(plot.plot_tools, "save_pdf_and_png", lambda *a, **kw: None)
    monkeypatch.setattr(plot.output_tools, "write_index_and_log", lambda *a, **kw: None)
    try:
        plot.make_plot(data, model, [], model.axes, None, None, colors=[], labels=[],
                       args=args, binwnorm=None if delta else 1.0, counts=False,
                       chi2=[None, None], meta={"meta_info": {}})
        fig = plt.gcf()
        top, bottom = fig.axes
        np.testing.assert_array_equal(bottom.get_xlim(), [0,12])
        assert all("–" not in label.get_text() for label in bottom.get_xticklabels())
        def read_points(ax):
            bars = next(c for c in ax.containers if getattr(c, "has_yerr", False))
            x, y = bars.lines[0].get_data()
            np.testing.assert_array_equal(x, [5,11])
            err = [(line[1,1] - line[0,1])/2 for line in bars.lines[2][-1].get_segments()]
            return y, err
        y, err = read_points(top)
        np.testing.assert_allclose(y, [30,8] if delta else [3,4])
        np.testing.assert_allclose(err, [3,2] if delta else [0.3,1.0])
        y, err = read_points(bottom)
        np.testing.assert_allclose(y, [-15,-4] if delta else [0.5,0.5])
        np.testing.assert_allclose(err, [3,2] if delta else [0.05,0.125])
        summary = fig.texts[-1].get_text()
        assert "Final bin [12, ∞)" in summary and "Prefit model  14" in summary
        assert "Data  7 ± 1" in summary
        if delta:
            assert "pb" not in summary and "Pred. − Data  7 ± 1" in summary
        else:
            assert "7 ± 1 pb" in summary and "Pred. / Data  2 ± 0.29" in summary
    finally:
        plt.close("all")


def test_binned_predictions(plot, tmp_path, hists):
    import json

    model, _ = hists
    source = tmp_path / "prediction.json"
    payload = {
        "edges": [0, 1, 3, 6],
        "prefitLabel": "Baseline",
        "series": [{"label": "LO", "values": {"y_1": [None, 2., 1.]}}],
    }
    source.write_text(json.dumps(payload))
    original = model.values().copy()
    label, overlays = plot.load_predictions(source, model, "y_1", "Prefit")
    assert label == "Baseline"
    assert len(overlays) == 1 and overlays[0][0] == "LO"
    np.testing.assert_allclose(overlays[0][1].values(), [np.nan, 2., 1.])
    np.testing.assert_array_equal(model.values(), original)
    assert not plot.load_predictions(source, model, "y_2", "Prefit")[1]
    payload["edges"][-1] = None
    source.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="prediction edges"):
        plot.load_predictions(source, model, "y_1", "Prefit")


@pytest.mark.parametrize("mode", ["ratio", "diff", "zero"])
def test_predictions_relative_to_prefit(plot, tmp_path, monkeypatch, mode):
    import json

    diff = mode != "ratio"
    zero = mode == "zero"
    axis = hist.axis.Variable([0, 10, 12, np.inf], name="pt", flow=False)
    model = hist.Hist(axis, storage=hist.storage.Weight())
    data = model.copy()
    model.values()[:] = 0 if zero else [15, 4, 14]
    model.variances()[:] = [4, 1, 9]  # The reference is fixed in data error bars.
    data.values()[:] = [30, 6, 7]
    data.variances()[:] = [9, 1, 1]
    source = tmp_path / "prediction.json"
    source.write_text(json.dumps({
        "edges": [0, 10, 12, None],
        "prefitLabel": "Pythia 8",
        "series": [{"label": "NLO", "values": {"y_1": [None, 24, 42]}}],
    }))
    flags = [
        "fit.hdf5", "--unfoldedXsec", "--predictionJson", str(source),
        "--noUncertainty", "--autoLowerRange", "--openBinSummary",
    ]
    flags += ["--noBinWidthNorm"] if diff else ["pb"]
    flags += ["--diff" if mode == "diff" else "--diffIfZeroReference"]
    args = plot.make_parser().parse_args(flags)
    monkeypatch.setattr(plot.plot_tools, "save_pdf_and_png", lambda *a, **kw: None)
    monkeypatch.setattr(plot.output_tools, "write_index_and_log", lambda *a, **kw: None)
    try:
        plot.make_plot(
            data, model, [], model.axes, None, None, colors=[], labels=[],
            args=args, selection_key="y_1", binwnorm=None if diff else 1.0,
            counts=False, chi2=[None, None], meta={"meta_info": {}},
        )
        fig = plt.gcf()
        top, bottom = fig.axes
        labels = {text.get_text() for text in top.get_legend().get_texts()}
        assert {"Data", "Pythia 8", "NLO"} <= labels
        assert bottom.get_ylabel() == ("Value − Pythia 8" if diff else "Ratio to Pythia 8")
        bars = next(c for c in bottom.containers if getattr(c, "has_yerr", False))
        expected = [30, 6] if zero else ([15, 2] if diff else [2, 1.5])
        np.testing.assert_allclose(bars.lines[0].get_ydata(), expected)
        errors = [np.ptp(line[:, 1]) / 2 for line in bars.lines[2][-1].get_segments()]
        np.testing.assert_allclose(errors, [3, 1] if diff else [0.2, 0.25])
        # The prediction starts at 10. Neither panel should draw the missing bin.
        lower_value = 24 if zero else (20 if diff else 6)
        for ax, value in [(top, 24 if diff else 12), (bottom, lower_value)]:
            paths = [patch.get_path().vertices for patch in ax.patches]
            (curve,) = [path for path in paths if path[:, 0].min() == 10]
            assert curve[:, 0].max() == 12
            np.testing.assert_allclose(curve[:, 1], value)
            assert ax.get_ylim()[1] > value
        summary = fig.texts[-1].get_text()
        assert "Final bin [12, ∞)" in summary and f"Pythia 8  {0 if zero else 14}" in summary
        assert "NLO  42" in summary and ("pb" in summary) == (not diff)
        comparison = "Data − Pythia 8  -7 ± 1" if diff else "Data / Pythia 8  0.5 ± 0.071"
        if zero:
            comparison = "Data − Pythia 8  7 ± 1"
        assert comparison in summary
    finally:
        plt.close("all")
