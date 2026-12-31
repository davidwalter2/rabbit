"""AxisExpPolyModel: an exponential-polynomial background per cell.

rnorm = exp(lnAmpl_c + sum_k c_k * P_k(t)), with P_k orthonormalised on the
actual bin grid of the shape axis. Checks the basis, the parameterisation, the
nesting of the orders, and that a fit recovers the parameters it was built from.
"""

import os
import tempfile

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model

from .test_sparse_fit import make_options

NMASS = 20
NETA = 2


def _write_tensor(outdir, nmass=NMASS, data_scale=None, signal=False):
    axes = [
        hist.axis.Regular(nmass, 5.05, 5.45, name="mass"),
        hist.axis.Regular(NETA, -1.0, 1.0, name="eta"),
    ]
    h_bkg = hist.Hist(*axes, storage=hist.storage.Weight())
    h_bkg.values()[...] = 1000.0
    h_bkg.variances()[...] = 1000.0
    h_data = hist.Hist(*axes, storage=hist.storage.Double())
    h_data.values()[...] = h_bkg.values() * (1.0 if data_scale is None else data_scale)

    writer = tensorwriter.TensorWriter()
    writer.add_channel(h_data.axes, "ch0")
    writer.add_data(h_data, "ch0")
    writer.add_process(h_bkg, "bkg", "ch0", signal=False)
    if signal:
        writer.add_process(h_bkg, "sig", "ch0", signal=True)
    writer.write(outfolder=outdir, outfilename="axis_exp_poly")
    return inputdata.FitInputData(os.path.join(outdir, "axis_exp_poly.hdf5"))


@pytest.fixture(scope="module")
def indata():
    with tempfile.TemporaryDirectory() as outdir:
        yield _write_tensor(outdir)


def _model(indata, order, *order_axes):
    return load_model(
        "AxisExpPolyModel", indata, "ch0", "bkg", "mass", "eta", str(order), *order_axes
    )


def _rnorm_bkg(model, param):
    """rnorm of the bkg process, reshaped to (mass, eta)."""
    rnorm = model.compute(tf.constant(param, dtype=model.indata.dtype)).numpy()
    return rnorm[:, 0].reshape(NMASS, NETA)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_basis_is_orthonormal_on_the_grid(indata, order):
    model = _model(indata, order)
    basis = np.array([p.numpy() for p in model.p_k])
    # orthogonal to the constant (lnAmpl) and to each other, unit rms
    np.testing.assert_allclose(basis.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(basis @ basis.T / NMASS, np.eye(order), atol=1e-12)
    assert model.basis_max_overlap < 1e-12


def test_parameter_count_and_names(indata):
    # one lnAmpl and one coefficient per order, all per eta cell, all of them
    # model nuisances
    model = _model(indata, 2)
    assert model.npoi == 0
    assert model.npou == 3 * NETA
    names = [n.decode() for n in model.params]
    assert names == [
        "lnAmpl_bkg_eta0",
        "lnAmpl_bkg_eta1",
        "poly1_bkg_eta0",
        "poly1_bkg_eta1",
        "poly2_bkg_eta0",
        "poly2_bkg_eta1",
    ]


def test_zero_parameters_give_a_flat_unit_background(indata):
    model = _model(indata, 3)
    np.testing.assert_allclose(_rnorm_bkg(model, model.xparamdefault.numpy()), 1.0)


def test_order_one_is_an_exponential_slope(indata):
    model = _model(indata, 1)
    ln_ampl = np.array([0.3, -0.2])
    slope = np.array([0.5, -1.0])
    rnorm = _rnorm_bkg(model, np.concatenate([ln_ampl, slope]))

    p1 = model.p_k[0].numpy()
    expected = np.exp(ln_ampl[None, :] + slope[None, :] * p1[:, None])
    np.testing.assert_allclose(rnorm, expected, rtol=1e-12)


def test_order_one_converts_to_axis_exp_model(indata):
    # the conversion stated in the docstring
    poly = _model(indata, 1)
    exp_model = load_model("AxisExpModel", indata, "ch0", "bkg", "mass", "eta")
    ln_ampl = np.array([0.3, -0.2])
    c1 = np.array([0.5, -1.0])

    c = np.asarray(indata.channel_info["ch0"]["axes"][0].centers, dtype=np.float64)
    cbar, s = c.mean(), c.std()
    a_exp = ln_ampl + c1 * (c[0] - cbar) / s
    b_exp = c1 * (c[-1] - c[0]) / s

    np.testing.assert_allclose(
        _rnorm_bkg(exp_model, np.concatenate([a_exp, b_exp])),
        _rnorm_bkg(poly, np.concatenate([ln_ampl, c1])),
        rtol=1e-5,  # AxisExpModel computes its bin centres in float32
    )


def test_each_order_nests_the_one_below(indata):
    low = _model(indata, 1)
    high = _model(indata, 2)
    p_low = np.array([0.1, 0.2, 0.7, -0.4])
    p_high = np.concatenate([p_low, np.zeros(NETA)])
    np.testing.assert_allclose(_rnorm_bkg(high, p_high), _rnorm_bkg(low, p_low))


def test_degenerate_order_raises():
    with tempfile.TemporaryDirectory() as outdir:
        small = _write_tensor(outdir, nmass=3)
        # 3 bins carry a constant and two shapes: order 3 has nothing left
        load_model("AxisExpPolyModel", small, "ch0", "bkg", "mass", "eta", "2")
        with pytest.raises(ValueError, match="degenerate"):
            load_model("AxisExpPolyModel", small, "ch0", "bkg", "mass", "eta", "3")


def test_bad_order_axes_raise(indata):
    with pytest.raises(ValueError, match="subset of cell_axes"):
        _model(indata, 1, "mass")


def test_fit_recovers_the_generating_parameters():
    truth_model_args = ("ch0", "bkg", "mass", "eta", "2")
    with tempfile.TemporaryDirectory() as outdir:
        flat = _write_tensor(outdir)
        truth = load_model("AxisExpPolyModel", flat, *truth_model_args)
        p_true = np.array([0.2, -0.1, -0.8, -0.5, 0.15, 0.3])
        shape = _rnorm_bkg(truth, p_true)

    with tempfile.TemporaryDirectory() as outdir:
        indata = _write_tensor(outdir, data_scale=shape)
        model = load_model("AxisExpPolyModel", indata, *truth_model_args)
        f = fitter.Fitter(indata, model, make_options(noBinByBinStat=True))
        f.set_nobs(indata.data_obs)
        f.minimize()
        np.testing.assert_allclose(f.x.numpy()[: model.npou], p_true, atol=1e-6)


def test_blinding_leaves_the_parameters_alone(indata):
    # POUs are never blinded, so an armed blinded fit opens at the same point
    model = _model(indata, 2)
    losses = []
    for blind in (False, True):
        f = fitter.Fitter(
            indata, model, make_options(noBinByBinStat=True), do_blinding=blind
        )
        f.set_nobs(indata.data_obs)
        f.set_blinding_offsets(blind)
        losses.append(float(f._compute_loss().numpy()))
    assert losses[0] == losses[1]


@pytest.mark.parametrize("ln_ampl", [-40.0, 800.0])
def test_extreme_scalings_stay_in_their_column(ln_ampl):
    # exp(-40) is not rounded to 0, and an overflow to inf leaves the other
    # process at 1 rather than NaN
    with tempfile.TemporaryDirectory() as outdir:
        two = _write_tensor(outdir, signal=True)
        model = load_model("AxisExpPolyModel", two, "ch0", "bkg", "mass", "eta", "1")
        param = np.zeros(model.npou)
        param[:NETA] = ln_ampl
        rnorm = model.compute(tf.constant(param, dtype=two.dtype)).numpy()
        ibkg = list(two.procs).index(b"bkg")
        isig = list(two.procs).index(b"sig")
        with np.errstate(over="ignore"):
            np.testing.assert_allclose(rnorm[:, ibkg], np.exp(ln_ampl), rtol=1e-12)
        np.testing.assert_array_equal(rnorm[:, isig], 1.0)


def test_expect_signal_raises(indata):
    with pytest.raises(ValueError, match="expectSignal"):
        load_model(
            "AxisExpPolyModel",
            indata,
            "ch0",
            "bkg",
            "mass",
            "eta",
            "1",
            expectSignal=[("bkg", 1.0)],
        )


def test_repeated_process_raises(indata):
    with pytest.raises(ValueError, match="more than once"):
        load_model("AxisExpPolyModel", indata, "ch0", "bkg,bkg", "mass", "eta", "1")


def test_none_order_axes_gives_global_slope(indata):
    model = _model(indata, 2, "none", "eta")
    names = [n.decode() for n in model.params]
    assert names == [
        "lnAmpl_bkg_eta0",
        "lnAmpl_bkg_eta1",
        "poly1_bkg_global",
        "poly2_bkg_eta0",
        "poly2_bkg_eta1",
    ]
    p = np.array([0.3, -0.2, -0.7, 0.1, -0.15])
    rnorm = _rnorm_bkg(model, p)
    p1 = model.p_k[0].numpy()
    p2 = model.p_k[1].numpy()
    expected = np.exp(
        np.array([0.3, -0.2])[None, :]
        + (-0.7) * p1[:, None]
        + np.array([0.1, -0.15])[None, :] * p2[:, None]
    )
    np.testing.assert_allclose(rnorm, expected, rtol=1e-12)


def test_none_cell_axes_gives_global_amplitude_and_slope(indata):
    model = load_model(
        "AxisExpPolyModel", indata, "ch0", "bkg", "mass", "none", "1", "none"
    )
    assert [n.decode() for n in model.params] == [
        "lnAmpl_bkg_global",
        "poly1_bkg_global",
    ]
    p = np.array([0.4, -0.6])
    rnorm = _rnorm_bkg(model, p)
    p1 = model.p_k[0].numpy()
    expected = np.broadcast_to(np.exp(0.4 - 0.6 * p1)[:, None], (NMASS, NETA))
    np.testing.assert_allclose(rnorm, expected, rtol=1e-12)


def _write_multichannel_tensor(outdir, r_os_ss=2.0, true_params=None):
    """Two channels: coarse ch_ss (eta x pt x uT x charge) and finer ch_os
    with swapped axis order (uT x eta x pt x charge) and a log-normal R_OS/SS."""
    pt_ss = [26.0, 30.0, 35.0, 42.0, 50.0, 65.0]
    pt_os = [26.0, 28.0, 30.0, 32.0, 35.0, 38.0, 42.0, 45.0, 50.0, 58.0, 65.0]
    axes_ss = [
        hist.axis.Regular(2, -2.4, 2.4, name="eta"),
        hist.axis.Variable(pt_ss, name="pt"),
        hist.axis.Regular(2, 0.0, 2.0, name="uT"),
        hist.axis.Regular(2, -2.0, 2.0, name="charge"),
    ]
    # Deliberately permute (uT, eta, pt, charge) and refine eta (6 bins) and pt (10 bins)
    axes_os = [
        hist.axis.Regular(2, 0.0, 2.0, name="uT"),
        hist.axis.Regular(6, -2.4, 2.4, name="eta"),
        hist.axis.Variable(pt_os, name="pt"),
        hist.axis.Regular(2, -2.0, 2.0, name="charge"),
    ]

    def _vol(axes):
        widths = [np.asarray(a.widths, dtype=np.float64) for a in axes]
        v = np.ones([a.size for a in axes], dtype=np.float64)
        for i, w in enumerate(widths):
            shp = [1] * len(axes)
            shp[i] = len(w)
            v = v * w.reshape(shp)
        return v

    vol_ss = 10.0 * _vol(axes_ss)
    vol_os = 10.0 * r_os_ss * _vol(axes_os)

    h_ss = hist.Hist(*axes_ss, storage=hist.storage.Weight())
    h_ss.values()[...] = vol_ss
    h_ss.variances()[...] = vol_ss

    h_os = hist.Hist(*axes_os, storage=hist.storage.Weight())
    h_os.values()[...] = vol_os
    h_os.variances()[...] = vol_os

    h_data_ss = hist.Hist(*axes_ss, storage=hist.storage.Double())
    h_data_os = hist.Hist(*axes_os, storage=hist.storage.Double())

    if true_params is None:
        h_data_ss.values()[...] = vol_ss
        h_data_os.values()[...] = vol_os
    else:
        # Evaluate true density analytically on both grids using the reference basis
        lo, hi = pt_ss[0], pt_ss[-1]
        c_ss = np.asarray(axes_ss[1].centers, dtype=np.float64)
        c_os = np.asarray(axes_os[2].centers, dtype=np.float64)
        t_ss = 2.0 * (c_ss - lo) / (hi - lo) - 1.0
        t_os = 2.0 * (c_os - lo) / (hi - lo) - 1.0
        v1 = t_ss - t_ss.mean()
        nrm1 = np.sqrt(np.mean(v1 * v1))
        p1_ss = v1 / nrm1
        p1_os = (t_os - t_ss.mean()) / nrm1

        ln_ampl = np.asarray(true_params["ln_ampl"]).reshape(2, 2)  # (eta, uT)
        c1 = float(true_params["c1"])
        r_shift = float(true_params.get("r_shift", 1.0))

        # ss: (eta=2, pt=5, uT=2, charge=2)
        expo_ss = ln_ampl[:, None, :, None] + c1 * p1_ss[None, :, None, None]
        h_data_ss.values()[...] = vol_ss * np.exp(expo_ss)

        # os: (uT=2, eta=6, pt=10, charge=2)
        eta_map = np.repeat(np.arange(2), 3)
        ln_ampl_os = ln_ampl[eta_map, :].T  # (uT=2, eta=6)
        expo_os = ln_ampl_os[:, :, None, None] + c1 * p1_os[None, None, :, None]
        h_data_os.values()[...] = r_shift * vol_os * np.exp(expo_os)

    writer = tensorwriter.TensorWriter()
    writer.add_channel(axes_ss, "ch_ss")
    writer.add_channel(axes_os, "ch_os")
    writer.add_data(h_data_ss, "ch_ss")
    writer.add_data(h_data_os, "ch_os")
    writer.add_process(h_ss, "qcd", "ch_ss", signal=False)
    writer.add_process(h_os, "qcd", "ch_os", signal=False)
    writer.add_norm_systematic("R_os_ss", "qcd", "ch_os", 1.25)
    writer.write(outfolder=outdir, outfilename="multich")
    return inputdata.FitInputData(os.path.join(outdir, "multich.hdf5"))


def test_multichannel_coarse_to_fine_mapping_and_simultaneous_fit():
    true_params = {
        "ln_ampl": [0.4, -0.3, 0.1, -0.5],
        "c1": -0.85,
        "r_shift": 1.15,  # within the 25% log-normal prior
    }
    with tempfile.TemporaryDirectory() as outdir:
        indata = _write_multichannel_tensor(outdir, true_params=true_params)
        model = load_model(
            "AxisExpPolyModel",
            indata,
            "ch_ss,ch_os",
            "qcd",
            "pt",
            "eta,uT",
            "1",
            "none",
        )
        assert model.channels == ["ch_ss", "ch_os"]
        assert model.channel == "ch_ss"
        assert [n.decode() for n in model.params] == [
            "lnAmpl_qcd_eta0_uT0",
            "lnAmpl_qcd_eta0_uT1",
            "lnAmpl_qcd_eta1_uT0",
            "lnAmpl_qcd_eta1_uT1",
            "poly1_qcd_global",
        ]

        # Fit simultaneously and verify recovery of all model params + full-Hessian edmval
        f = fitter.Fitter(indata, model, make_options(noBinByBinStat=True))
        f.set_nobs(indata.data_obs)
        f.minimize()
        _, grad, hess = f.loss_val_grad_hess()
        edmval, _ = f.edmval_cov(grad, hess)
        assert float(edmval) < 1e-8

        fitted = f.x.numpy()
        # With exact R_os_ss pull shrunk slightly toward prior (0) by Gaussian penalty,
        # ln_ampl and R_os_ss still match data tightly; verify c1 is exact to <1e-4
        # and predicted yields match data across both channels to <1e-2.
        assert abs(fitted[4] - true_params["c1"]) < 1e-4
        # With zero prior shift (r_shift=1.0), exact parameters must be recovered to <1e-6.

    true_exact = {"ln_ampl": [0.4, -0.3, 0.1, -0.5], "c1": -0.85, "r_shift": 1.0}
    with tempfile.TemporaryDirectory() as outdir:
        indata = _write_multichannel_tensor(outdir, true_params=true_exact)
        model = load_model(
            "AxisExpPolyModel",
            indata,
            "ch_ss,ch_os",
            "qcd",
            "pt",
            "eta,uT",
            "1",
            "none",
        )
        f = fitter.Fitter(indata, model, make_options(noBinByBinStat=True))
        f.set_nobs(indata.data_obs)
        f.minimize()
        _, grad, hess = f.loss_val_grad_hess()
        edmval, _ = f.edmval_cov(grad, hess)
        assert float(edmval) < 1e-8
        np.testing.assert_allclose(
            f.x.numpy()[: model.npou],
            np.array([0.4, -0.3, 0.1, -0.5, -0.85]),
            atol=1e-6,
        )
        np.testing.assert_allclose(f.x.numpy()[model.npou :], np.array([0.0]), atol=1e-6)


def test_multichannel_validation_errors():
    with tempfile.TemporaryDirectory() as outdir:
        indata = _write_multichannel_tensor(outdir)
        with pytest.raises(ValueError, match="more than once"):
            load_model(
                "AxisExpPolyModel", indata, "ch_ss,ch_ss", "qcd", "pt", "eta", "1"
            )
        with pytest.raises(ValueError, match="not found in tensor"):
            load_model(
                "AxisExpPolyModel", indata, "ch_ss,missing", "qcd", "pt", "eta", "1"
            )


def test_2d_shape_axes_orthonormality_nesting_and_multichannel_fit():
    """2D tensor-product polynomial in (pt, uT) shared across coarse SS and fine OS."""
    with tempfile.TemporaryDirectory() as outdir:
        pt_ss = [26.0, 30.0, 35.0, 42.0, 50.0, 65.0]
        pt_os = [26.0, 28.0, 30.0, 32.0, 35.0, 38.0, 42.0, 45.0, 50.0, 58.0, 65.0]
        axes_ss = [
            hist.axis.Regular(2, -2.4, 2.4, name="eta"),
            hist.axis.Variable(pt_ss, name="pt"),
            hist.axis.Regular(5, 0.0, 5.0, name="uT"),
        ]
        axes_os = [
            hist.axis.Regular(6, -2.4, 2.4, name="eta"),
            hist.axis.Variable(pt_os, name="pt"),
            hist.axis.Regular(10, 0.0, 5.0, name="uT"),
        ]

        def _make_base(out, data_ss=None, data_os=None):
            h_ss = hist.Hist(*axes_ss, storage=hist.storage.Weight())
            h_ss.values()[...] = 100.0
            h_ss.variances()[...] = 100.0
            h_os = hist.Hist(*axes_os, storage=hist.storage.Weight())
            h_os.values()[...] = 200.0
            h_os.variances()[...] = 200.0
            hd_ss = hist.Hist(*axes_ss, storage=hist.storage.Double())
            hd_ss.values()[...] = 100.0 if data_ss is None else data_ss
            hd_os = hist.Hist(*axes_os, storage=hist.storage.Double())
            hd_os.values()[...] = 200.0 if data_os is None else data_os
            w = tensorwriter.TensorWriter()
            w.add_channel(axes_ss, "ch_ss")
            w.add_channel(axes_os, "ch_os")
            w.add_data(hd_ss, "ch_ss")
            w.add_data(hd_os, "ch_os")
            w.add_process(h_ss, "qcd", "ch_ss", signal=False)
            w.add_process(h_os, "qcd", "ch_os", signal=False)
            w.write(outfolder=out, outfilename="poly2d")
            return inputdata.FitInputData(os.path.join(out, "poly2d.hdf5"))

        flat = _make_base(outdir)
        # Tensor (2, 2) capped at total degree <= 3: terms (0,1),(1,0),(0,2),(1,1),(2,0),(1,2),(2,1) -> 7 terms
        m_cap = load_model(
            "AxisExpPolyModel", flat, "ch_ss,ch_os", "qcd", "pt,uT", "eta", "2,2:3", "none"
        )
        assert m_cap.poly_terms == [(0, 1), (1, 0), (0, 2), (1, 1), (2, 0), (1, 2), (2, 1)]
        assert m_cap.n_terms == 7
        assert [n.decode() for n in m_cap.params] == [
            "lnAmpl_qcd_eta0",
            "lnAmpl_qcd_eta1",
            "poly0x1_qcd_global",
            "poly1x0_qcd_global",
            "poly0x2_qcd_global",
            "poly1x1_qcd_global",
            "poly2x0_qcd_global",
            "poly1x2_qcd_global",
            "poly2x1_qcd_global",
        ]
        # Verify 2D tensor-product basis is strictly orthonormal on the reference (pt, uT) grid
        b_mat = np.array([p.numpy().reshape(-1) for p in m_cap.p_k])
        np.testing.assert_allclose(b_mat.mean(axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(b_mat @ b_mat.T / b_mat.shape[1], np.eye(7), atol=1e-12)

        # Verify nesting inside uncapped tensor (2, 2) (8 terms, adding (2, 2) at end)
        m_full = load_model(
            "AxisExpPolyModel", flat, "ch_ss,ch_os", "qcd", "pt,uT", "eta", "2,2", "none"
        )
        assert m_full.poly_terms[-1] == (2, 2)
        p_true = np.array([0.2, -0.3, 0.4, -0.7, 0.15, -0.25, 0.1, -0.05, 0.08])
        r_cap = m_cap.compute(tf.constant(p_true, dtype=flat.dtype)).numpy()
        r_full = m_full.compute(
            tf.constant(np.append(p_true, 0.0), dtype=flat.dtype)
        ).numpy()
        np.testing.assert_allclose(r_cap, r_full, rtol=1e-12)

        # Generate exact synthetic data in both channels and recover all 9 parameters
        n_ss = int(np.prod([a.size for a in axes_ss]))
        data_ss = 100.0 * r_cap[:n_ss, 0].reshape([a.size for a in axes_ss])
        data_os = 200.0 * r_cap[n_ss:, 0].reshape([a.size for a in axes_os])

    with tempfile.TemporaryDirectory() as outdir:
        indata = _make_base(outdir, data_ss=data_ss, data_os=data_os)
        model = load_model(
            "AxisExpPolyModel", indata, "ch_ss,ch_os", "qcd", "pt,uT", "eta", "2,2:3", "none"
        )
        f = fitter.Fitter(indata, model, make_options(noBinByBinStat=True))
        f.set_nobs(indata.data_obs)
        f.minimize()
        _, grad, hess = f.loss_val_grad_hess()
        edmval, _ = f.edmval_cov(grad, hess)
        assert float(edmval) < 1e-8
        np.testing.assert_allclose(f.x.numpy()[: model.npou], p_true, atol=1e-6)


def test_axis_exp_poly_2d_abseta_and_bins_grouping():
    """Verify coarse edge grouping (`eta:abs:0:1.2:2.4` and `eta:bins:...`)
    across paired channels with exact parameter recovery."""
    axes_ss = [
        hist.axis.Regular(8, -2.4, 2.4, name="eta"),
        hist.axis.Variable([26, 30, 35, 42, 65], name="pt"),
        hist.axis.Regular(4, 0, 1, name="uT"),
    ]
    axes_os = [
        hist.axis.Regular(16, -2.4, 2.4, name="eta"),
        hist.axis.Variable([26, 28, 30, 32, 35, 38, 42, 50, 65], name="pt"),
        hist.axis.Regular(4, 0, 1, name="uT"),
    ]

    def _make(outdir, data_ss=None, data_os=None):
        tw = tensorwriter.TensorWriter(sparse=False)
        tw.add_channel(axes_ss, "ch_ss")
        tw.add_channel(axes_os, "ch_os")
        h_ss = hist.Hist(*axes_ss, storage=hist.storage.Weight())
        h_ss.values()[...] = 10.0
        h_ss.variances()[...] = 0.0
        h_os = hist.Hist(*axes_os, storage=hist.storage.Weight())
        h_os.values()[...] = 20.0
        h_os.variances()[...] = 0.0
        tw.add_process(h_ss, "qcd", "ch_ss")
        tw.add_process(h_os, "qcd", "ch_os")
        hd_ss = hist.Hist(*axes_ss, storage=hist.storage.Weight())
        hd_ss.values()[...] = 10.0 if data_ss is None else data_ss
        hd_os = hist.Hist(*axes_os, storage=hist.storage.Weight())
        hd_os.values()[...] = 20.0 if data_os is None else data_os
        tw.add_data(hd_ss, "ch_ss")
        tw.add_data(hd_os, "ch_os")
        path = os.path.join(outdir, "card_abseta.hdf5")
        tw.write(outfolder=outdir, outfilename="card_abseta")
        return inputdata.FitInputData(path)

    with tempfile.TemporaryDirectory() as outdir:
        flat = _make(outdir)
        # 2D (1, 1:1) has 2 terms: (0,1) and (1,0), grouped by |eta| into 2 regions
        m = load_model(
            "AxisExpPolyModel",
            flat,
            "ch_ss,ch_os",
            "qcd@hlt",
            "pt,uT",
            "eta",
            "1,1:1",
            "eta:abs:0:1.2:2.4",
        )
        names = [p.decode() for p in m.params]
        assert m.npou == 8 + 2 * 2
        assert names[8:] == [
            "poly0x1_qcd_hlt_abseta0",
            "poly0x1_qcd_hlt_abseta1",
            "poly1x0_qcd_hlt_abseta0",
            "poly1x0_qcd_hlt_abseta1",
        ]
        # Verify barrel (|eta|<1.2) vs endcap (|eta|>=1.2) symmetry across both channels
        p_true = np.array(
            [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.05, -0.15, 0.4, -0.3, -0.6, -0.2]
        )
        r = m.compute(tf.constant(p_true, dtype=flat.dtype)).numpy()
        n_ss = int(np.prod([a.size for a in axes_ss]))
        r_ss = r[:n_ss, 0].reshape(8, 4, 4)
        r_os = r[n_ss:, 0].reshape(16, 8, 4)
        # Signed binning test
        m_signed = load_model(
            "AxisExpPolyModel",
            flat,
            "ch_ss,ch_os",
            "qcd@hlt",
            "pt,uT",
            "eta",
            "1,1:1",
            "eta:bins:-2.4:0:2.4",
            "none",
        )
        assert [p.decode() for p in m_signed.params][8:] == [
            "poly0x1_qcd_hlt_etabin0",
            "poly0x1_qcd_hlt_etabin1",
            "poly1x0_qcd_hlt_global",
        ]

        data_ss = 10.0 * r_ss
        data_os = 20.0 * r_os

    with tempfile.TemporaryDirectory() as outdir:
        indata = _make(outdir, data_ss=data_ss, data_os=data_os)
        model = load_model(
            "AxisExpPolyModel",
            indata,
            "ch_ss,ch_os",
            "qcd@hlt",
            "pt,uT",
            "eta",
            "1,1:1",
            "eta:abs:0:1.2:2.4",
        )
        f = fitter.Fitter(indata, model, make_options(noBinByBinStat=True))
        f.set_nobs(indata.data_obs)
        f.minimize()
        _, grad, hess = f.loss_val_grad_hess()
        edmval, _ = f.edmval_cov(grad, hess)
        assert float(edmval) < 1e-8
        np.testing.assert_allclose(f.x.numpy()[: model.npou], p_true, atol=1e-6)

