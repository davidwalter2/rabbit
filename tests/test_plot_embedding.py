"""Caller-owned panels share the CLI plotters without writing any files."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import hist
import numpy as np
import pytest


def test_covariance_panel():
    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("seaborn")
    from rabbit.covariance_plot import draw_matrix

    fig, ax = plt.subplots()
    try:
        h = hist.Hist(*(hist.axis.Integer(0, 2) for _ in range(4)))
        values = np.diag([4.0, 9.0, 1.0, 0.0])
        values[1, 0] = values[0, 1] = 3.0
        h.values()[...] = values.reshape(2, 2, 2, 2)
        with np.errstate(divide="raise", invalid="raise"):
            assert (
                draw_matrix(
                    ax,
                    h,
                    correlation=True,
                    cbar=False,
                    ticklabels=list("abcd"),
                    vmin=-0.75,
                )
                is ax
            )
        assert ax.collections[0].get_clim() == (-0.75, 1.0)
        image = ax.collections[0].get_array().reshape(4, 4)
        assert image[0, 1] == pytest.approx(0.5)
        assert np.all(image.mask[-1]) and np.all(image.mask[:, -1])
        assert len(fig.axes) == 1
        assert [t.get_text() for t in ax.get_xticklabels()] == list("abcd")
        with pytest.raises(ValueError, match="square"):
            draw_matrix(ax, np.ones((2, 3)))
    finally:
        plt.close(fig)


def test_hist_panel(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("mplhep")
    module = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "bin/rabbit_plot_hists.py")
    )
    args = module["make_parser"]().parse_args(
        ["card.hdf5", "--noLowerPanel", "--unfoldedXsec"]
    )
    h = hist.Hist(hist.axis.Integer(0, 2, name="x"), storage=hist.storage.Weight())
    h.values()[...] = [10, 12]
    h.variances()[...] = [2, 3]
    fig, ax = plt.subplots()
    try:
        before = plt.get_fignums()
        ax.set_ylim(-10.0, 40.0)
        ax.set_ylabel("caller")

        def draw():
            module["make_plot"](
                h,
                h,
                [],
                h.axes,
                str(tmp_path),
                SimpleNamespace(),
                colors=[],
                labels=[],
                args=args,
                counts=False,
                binwnorm=None,
                panel_axis=ax,
            )

        draw()
        assert ax.has_data()
        assert ax.get_ylim() == (-10.0, 40.0)
        assert ax.get_ylabel() == "caller"
        assert plt.get_fignums() == before
        assert not list(tmp_path.iterdir())
        args.noLowerPanel = False
        with pytest.raises(ValueError, match="noLowerPanel"):
            draw()
    finally:
        plt.close(fig)
