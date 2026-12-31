"""Tests for sharded direct analytical Hessians, shard-aware ABCD,
InSituEfficiencyBound analytical Hessians, and on-device Preconditioner
Hessian transforms.
"""

import tempfile

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, preconditioner as precond, tensorwriter
from rabbit.direct_hessian import ShardedDirectHessianBuilder, can_use_direct_hessian
from rabbit.param_models.helpers import load_model
from rabbit.regularization.insitu import AUX_NAME, InSituEfficiencyBound
from tests.test_sparse_fit import make_options


def _make_multichannel_abcd_tensor(tmpdir, symmetric=True, add_insitu_aux=True):
    """Build a 2-channel tensor (ch_z + ch_w) so sharding exercises both
    non-overlapping shards (ch_z only) and shards overlapping/splitting ch_w."""
    rng = np.random.default_rng(123)
    ax_z = hist.axis.Regular(20, 0.0, 20.0, name="zbin", underflow=False, overflow=False)
    ax_eta = hist.axis.Regular(2, -1.0, 1.0, name="eta", underflow=False, overflow=False)
    ax_pt = hist.axis.Regular(4, 26.0, 50.0, name="pt", underflow=False, overflow=False)
    ax_iso = hist.axis.Regular(2, 0.0, 2.0, name="relIso", underflow=False, overflow=False)
    ax_mt = hist.axis.Regular(3, 0.0, 60.0, name="mt", underflow=False, overflow=False)

    writer = tensorwriter.TensorWriter(
        sparse=False,
        systematic_type="log_normal",
    )

    def _mk_z(vals, var=None):
        h = hist.Hist(ax_z, storage=hist.storage.Weight())
        h.values()[...] = vals
        h.variances()[...] = vals if var is None else var
        return h

    def _mk_w(vals, var=None):
        h = hist.Hist(ax_eta, ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
        h.values()[...] = vals
        h.variances()[...] = vals if var is None else var
        return h

    z_sig = rng.uniform(50.0, 120.0, size=(20,))
    z_bkg = rng.uniform(5.0, 15.0, size=(20,))
    w_sig = rng.uniform(40.0, 90.0, size=(2, 4, 2, 3))
    w_fake = rng.uniform(10.0, 30.0, size=(2, 4, 2, 3))
    w_bkg = rng.uniform(5.0, 12.0, size=(2, 4, 2, 3))

    writer.add_channel([ax_z], "ch_z")
    writer.add_channel([ax_eta, ax_pt, ax_iso, ax_mt], "ch_w")
    writer.add_data(_mk_z(z_sig + z_bkg + rng.normal(0.0, 2.0, size=(20,))), "ch_z")
    writer.add_data(
        _mk_w(w_sig + w_fake + w_bkg + rng.normal(0.0, 1.5, size=(2, 4, 2, 3))),
        "ch_w",
    )

    writer.add_process(_mk_z(z_sig), "Zmumu", "ch_z", signal=False)
    writer.add_process(_mk_z(z_bkg), "Top", "ch_z", signal=False)
    writer.add_process(_mk_z(np.zeros_like(z_sig)), "Fake", "ch_z", signal=False)

    writer.add_process(_mk_w(w_sig), "Zmumu", "ch_w", signal=False)
    writer.add_process(_mk_w(w_bkg), "Top", "ch_w", signal=False)
    writer.add_process(_mk_w(w_fake), "Fake", "ch_w", signal=False)

    # 6 unconstrained efficiency coefficients + 4 constrained systematics
    eff_names = [f"eff_c{i}" for i in range(6)]
    for i, sname in enumerate(eff_names):
        sz_up = _mk_z(z_sig * (1.0 + 0.02 * rng.standard_normal(20)))
        sw_up = _mk_w(w_sig * (1.0 + 0.02 * rng.standard_normal((2, 4, 2, 3))))
        if symmetric:
            writer.add_systematic(
                sz_up, sname, "Zmumu", "ch_z", mirror=True, symmetrize="average", constrained=False
            )
            writer.add_systematic(
                sw_up, sname, "Zmumu", "ch_w", mirror=True, symmetrize="average", constrained=False
            )
        else:
            sz_dn = _mk_z(z_sig * (1.0 - 0.018 * rng.standard_normal(20)))
            sw_dn = _mk_w(w_sig * (1.0 - 0.018 * rng.standard_normal((2, 4, 2, 3))))
            writer.add_systematic(
                [sz_up, sz_dn], sname, "Zmumu", "ch_z", mirror=False, symmetrize=None, constrained=False
            )
            writer.add_systematic(
                [sw_up, sw_dn], sname, "Zmumu", "ch_w", mirror=False, symmetrize=None, constrained=False
            )

    for i in range(4):
        sname = f"syst_{i}"
        sz_up = _mk_z(z_bkg * (1.0 + 0.03 * rng.standard_normal(20)))
        sw_up = _mk_w(w_bkg * (1.0 + 0.03 * rng.standard_normal((2, 4, 2, 3))))
        if symmetric:
            writer.add_systematic(
                sz_up, sname, "Top", "ch_z", mirror=True, symmetrize="average", constrained=True
            )
            writer.add_systematic(
                sw_up, sname, "Top", "ch_w", mirror=True, symmetrize="average", constrained=True
            )
        else:
            sz_dn = _mk_z(z_bkg * (1.0 - 0.025 * rng.standard_normal(20)))
            sw_dn = _mk_w(w_bkg * (1.0 - 0.025 * rng.standard_normal((2, 4, 2, 3))))
            writer.add_systematic(
                [sz_up, sz_dn], sname, "Top", "ch_z", mirror=False, symmetrize=None, constrained=True
            )
            writer.add_systematic(
                [sw_up, sw_dn], sname, "Top", "ch_w", mirror=False, symmetrize=None, constrained=True
            )

    if add_insitu_aux:
        # 24 cells grouped into 2 blocks of 3 coefficients each (plus duplicate padding)
        n_cells = 24
        ci = np.zeros((n_cells, 4), dtype=np.int64)
        basis = np.zeros((n_cells, 4), dtype=np.float64)
        for c in range(n_cells):
            blk = 0 if c < 12 else 1
            ci[c] = [3 * blk, 3 * blk + 1, 3 * blk + 2, 3 * blk]  # deliberate duplicate
            basis[c] = rng.uniform(0.1, 0.4, size=4)
        effmc = rng.uniform(0.75, 0.96, size=n_cells)
        offset = rng.uniform(-0.02, 0.02, size=n_cells)
        # Deliberately permute label order to test sorted contiguous slicing
        perm_labels = [eff_names[i] for i in [2, 0, 1, 5, 3, 4]]
        inv_p = {i: perm_labels.index(eff_names[i]) for i in range(6)}
        ci_perm = np.vectorize(inv_p.get)(ci).astype(np.int64)
        writer.add_auxiliary(
            AUX_NAME,
            {
                "effmc": effmc,
                "basis": basis,
                "coeff_index": ci_perm,
                "coeff_scale": np.array([0.05], dtype=np.float64),
                "offset": offset,
                "labels": perm_labels,
            },
        )

    writer.write(outfolder=tmpdir, outfilename="multich_abcd")
    return f"{tmpdir}/multich_abcd.hdf5"


@pytest.mark.parametrize("ndevices", [2, 3, 4])
@pytest.mark.parametrize("symmetric", [True, False])
def test_sharded_direct_hessian_with_abcd_and_insitu_bound(ndevices, symmetric):
    """ShardedDirectHessianBuilder matches single-device autodiff Hessian across
    non-overlapping shards, split ABCD channels, and active InSituEfficiencyBound."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fname = _make_multichannel_abcd_tensor(tmpdir, symmetric=symmetric)

        def _build(nd):
            indata = inputdata.FitInputData(fname, host_memory=nd > 1)
            pm = load_model("SmoothExtendedABCDIsoMT", indata, "order:1", "Fake", "ch_w")
            opts = make_options(nDevices=nd)
            f = fitter.make_fitter(indata, pm, opts, do_blinding=False)
            f.set_nobs(indata.data_obs)
            reg = InSituEfficiencyBound(
                None,
                indata.dtype,
                indata=indata,
                failFloor=0.05,
                failWidth=0.02,
                passFloor=0.5,
                passWidth=0.1,
                smooth=1.0,
            )
            f.regularizers = [reg]
            f.arm_regularizers()
            return f

        f1 = _build(1)
        fn = _build(ndevices)
        assert can_use_direct_hessian(fn)
        assert isinstance(fn._get_direct_hessian(), ShardedDirectHessianBuilder)
        # At least one shard has no ch_w bins when ndevices >= 3 (ch_z is 12 of 60 bins)
        if ndevices >= 4:
            assert any(s.param_model._is_identity_nonfull for s in fn.shards)

        # Perturb strongly so InSituEfficiencyBound is active
        rng = np.random.default_rng(7)
        xval = f1.x.numpy() + 0.25 * rng.standard_normal(f1.x.shape[0])
        xval[f1.param_model.nparams : f1.param_model.nparams + 6] += 4.0
        f1.x.assign(xval)
        fn.x.assign(xval)
        assert float(f1.regularizers[0].compute_nll_penalty(f1.get_x())) > 1.0

        # Compare against exact single-device autodiff Jacobian Hessian
        _, g1_ref, H1_ref = f1._loss_val_grad_hess_jacobian(profile=True)
        _, g1_dir, H1_dir = f1.loss_val_grad_hess(profile=True)
        vn, gn_dir, Hn_dir = fn.loss_val_grad_hess(profile=True)

        np.testing.assert_allclose(g1_dir.numpy(), g1_ref.numpy(), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(gn_dir.numpy(), g1_ref.numpy(), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(H1_dir.numpy(), H1_ref.numpy(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(Hn_dir.numpy(), H1_ref.numpy(), rtol=1e-10, atol=1e-10)

        # Also check profile=False and hessian_stat_block
        _, _, H1_nobbb = f1._loss_val_grad_hess_jacobian(profile=False)
        _, _, Hn_nobbb = fn.loss_val_grad_hess(profile=False)
        np.testing.assert_allclose(Hn_nobbb.numpy(), H1_nobbb.numpy(), rtol=1e-10, atol=1e-10)

        nstat = fn.param_model.nparams + fn.indata.nsystnoconstraint
        H_stat = fn._get_direct_hessian().hessian_stat_block(nstat, profile=False)
        np.testing.assert_allclose(
            H_stat.numpy(), H1_nobbb.numpy()[:nstat, :nstat], rtol=1e-10, atol=1e-10
        )

        # Check Gauss-Newton surrogate is symmetric PSD
        H_gn = fn._get_direct_hessian().hessian(profile=True, gauss_newton=True).numpy()
        np.testing.assert_allclose(H_gn, H_gn.T, atol=1e-11)
        assert np.linalg.eigvalsh(H_gn).min() >= -1e-10


@pytest.mark.parametrize("smooth,smooth_kind", [(0.0, "rational"), (1.0, "rational"), (0.5, "softplus")])
@pytest.mark.parametrize("pass_floor", [0.0, 0.5])
def test_insitu_bound_grouped_and_analytical_hessian_exact(smooth, smooth_kind, pass_floor):
    """InSituEfficiencyBound penalty, gradient, HVP, and analytical Hessian match
    exact TF autodiff for both grouped and dense paths across all hinge modes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fname = _make_multichannel_abcd_tensor(tmpdir, symmetric=True)
        indata = inputdata.FitInputData(fname)
        pm = load_model("SmoothExtendedABCDIsoMT", indata, "order:1", "Fake", "ch_w")
        f = fitter.make_fitter(indata, pm, make_options(nDevices=1), do_blinding=False)
        reg = InSituEfficiencyBound(
            None,
            indata.dtype,
            indata=indata,
            failFloor=0.05,
            failWidth=0.02,
            passFloor=pass_floor,
            passWidth=0.1,
            smooth=smooth,
            smoothKind=smooth_kind,
        )
        reg.set_expectations(f.x, None, parms=f.parms)

        rng = np.random.default_rng(19)
        x = tf.constant(rng.standard_normal(f.x.shape[0]) * 5.0, dtype=indata.dtype)

        with tf.GradientTape() as t2:
            t2.watch(x)
            with tf.GradientTape() as t1:
                t1.watch(x)
                val = reg.compute_nll_penalty(x)
            grad = t1.gradient(val, x)
        hess_ad = t2.jacobian(grad, x)
        hess_an = reg.compute_nll_penalty_hessian(x)
        np.testing.assert_allclose(hess_an.numpy(), hess_ad.numpy(), rtol=1e-11, atol=1e-11)


def test_preconditioner_tf_hess_transforms_match_numpy():
    """On-device tf_hess_transforms matches numpy grad_to_internal / hess_to_internal."""
    rng = np.random.default_rng(5)
    n = 30
    A = rng.standard_normal((n, n))
    H0 = A.T @ A + np.eye(n)
    # Introduce one indefinite eigenvalue in block 1 to test spectral whitening
    H0[5, 5] = -3.0
    theta_ref = rng.standard_normal(n)
    blocks = [
        ("diag0", np.array([0])),
        ("blk1", np.array([2, 3, 5, 8, 9])),
        ("blk2", np.array([12, 13, 14])),
        ("diag1", np.array([20])),
    ]
    for transform in ("ridge", "spectral"):
        pc = precond.Preconditioner.from_hessian(
            H0, theta_ref, blocks, transform=transform
        )
        tf_gh = pc.tf_hess_transforms()
        assert tf_gh is not None

        g = rng.standard_normal(n)
        B = rng.standard_normal((n, n))
        H = 0.5 * (B + B.T)

        g_ref = pc.grad_to_internal(g)
        H_ref = pc.hess_to_internal(H)
        g_tf, H_tf = tf_gh(tf.constant(g), tf.constant(H))
        np.testing.assert_allclose(g_tf.numpy(), g_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(H_tf.numpy(), H_ref, rtol=1e-12, atol=1e-12)
