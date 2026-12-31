"""Limited-MC-statistics de-biasing: the k-fold cross-fit (--mcStatDebias kfold).

* The objective is the delete-one jackknife k L_full - (k-1)/k sum_r L_r: it
  equals that combination of the ordinary likelihoods of k + 1 tensors written
  separately, from the full sample and from the k samples without one fold.
* k = 2: point, curvature and sandwich equal the numpy two-half jackknife.
* any k: the curvature equals the complete pairwise U-statistic
  A_k = k/(k-1) [F_full - sum_i F_i], in either covMode. Over random fold splits
  of one MC sample its mean is the continuous-M curvature and its variance
  falls as 1/(k-1) (closed form); over an MC ensemble sigma(dif) is centred on
  sigma_inf.
* Separately profiled jackknife terms, the compensator, the split-contrast
  meat and the Gauss-Newton marginal term against their closed forms.
* Sparse-mode fold storage gives exactly the dense result; the writer's
  per-fold variances and clipping, and its split logk, that of the samples
  without one fold; empty replicas.
"""

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata
from rabbit.param_models import helpers as ph
from rabbit.tensorwriter import TensorWriter
from tests.mcstat_helpers import (
    DDIF,
    DEGEN_NBINS,
    DEGEN_SEED,
    LINEAR_CHISQ,
    SMALL_NBINS,
    _driver,
    _fisher,
    _fold_fitter,
    _fold_hist,
    _hist1d,
    _set_param,
    _write,
    degenerate_toy_arrays,
    fit_toy,
    leave_one_out,
    make_folded_syst_toy,
    make_mcstat_moment_toy,
    make_small_fold_toy,
    sigma,
    split_into_folds,
)

# ---------------------------------------------------------------------------
# toy builders
# ---------------------------------------------------------------------------


def make_twohalf_toy(
    path, k=2, sparse=False, systematic_type="log_normal", seed=DEGEN_SEED
):
    """Degenerate toy whose two processes (flat, step) carry k MC-stat folds
    (add_process(fold_axis=...)); the full template is the sum of the folds.
    Returns (filename, arrays) as degenerate_toy_arrays(k)."""
    arr = degenerate_toy_arrays(k=k, seed=seed)
    ax = hist.axis.Regular(DEGEN_NBINS, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=sparse, systematic_type=systematic_type)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, arr["data"]), "ch0")
    for name, folds in zip(("flat", "step"), arr["folds"]):
        tw.add_process(
            _fold_hist(ax, folds), name, "ch0", signal=True, fold_axis="mcfold"
        )
    fname = f"toy_folds_k{k}_{'sp' if sparse else 'de'}_{systematic_type}.hdf5"
    return _write(tw, path, fname), arr


def make_folded_process_toy(
    path, k=4, sparse=False, systematic_type="log_normal", nbins=40, seed=13
):
    """One folded signal process 'sig' (k folds) with an ordinary (unfolded,
    shared-logk) linear shape systematic 'shp'. Asimov data = the nominal.
    Returns the filename."""
    rng = np.random.default_rng(seed)
    nom = np.linspace(900.0, 1100.0, nbins)
    folds = split_into_folds(rng, rng.poisson(nom), k)
    x = np.linspace(0.0, 1.0, nbins)
    ax = hist.axis.Regular(nbins, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=sparse, systematic_type=systematic_type)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, nom), "ch0")
    tw.add_process(_fold_hist(ax, folds), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_systematic(_hist1d(ax, nom * (1 + 0.1 * (x - 0.5))), "shp", "sig", "ch0")
    name = f"toy_foldproc_k{k}_{'sp' if sparse else 'de'}_{systematic_type}.hdf5"
    return _write(tw, path, name)


def replicas(folds):
    """The leave-one-out templates at the full-sample normalization."""
    k = len(folds)
    return k / (k - 1.0) * leave_one_out(folds)


def kfold_ustatistic(fold_templates, V):
    """Complete pairwise U-statistic curvature A_k = k/(k-1) [F_full - sum F_i]
    for per-fold templates [k][nbins, nparams] (full = sum of folds)."""
    k = len(fold_templates)
    full = sum(fold_templates)
    return (k / (k - 1.0)) * (
        _fisher(full, V) - sum(_fisher(T, V) for T in fold_templates)
    )


# ---------------------------------------------------------------------------
# k = 2 (the two-half jackknife)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def twohalf_toy(tmp_path_factory):
    path = tmp_path_factory.mktemp("mcstat_twohalf")
    fn, arr = make_twohalf_toy(path, k=2)
    return dict(fn=fn, arrays=arr, out=path)


def split_meat_reference(F, y, V, th):
    """Closed-form split-contrast meat of a linear chisq fold fit whose terms
    are (y - n_r)^2 / (2V) (no bin-by-bin stat: V = data variance; static
    normal-additive: V = data + sigma^2), F the fold templates [k, nbins,
    nproc] (unit weights: variances = values), at the point th. X(F) =
    d^2 L_cf / dx dF at the realized split z and at the mean split 0, L = X(0),
    Q = X(z) - X(0), B = L C L^T + 1/2 Q C Q^T, C = diag(v) - v v^T / sum(v).
    The full-sample term, the same for every fold, drops out (C 1 = 0)."""
    k, nb, nproc = F.shape

    def mixed(F):
        X = np.zeros((nproc, k, nb, nproc))
        c, dJ = -(k - 1.0) / k, k / (k - 1.0)  # weight, d(replica) / d(fold)
        for r, J in enumerate(replicas(F)):  # [nb, nproc]
            res = y - J @ th
            for i in range(k):
                if i == k - 1 - r:  # the fold it lacks
                    continue
                for q in range(nproc):
                    X[q, i, :, q] -= c * dJ * res / V
                    for p in range(nproc):
                        X[q, i, :, p] += c * J[:, q] * dJ * th[p] / V
        return X

    v = F

    def quad(X):
        return np.einsum("qibp,ibp,ribp->qr", X, v, X) - np.einsum(
            "qibp,ibp,jbp,rjbp->qr", X, v, v / v.sum(0, keepdims=True), X
        )

    Xz = mixed(F)
    X0 = mixed(np.broadcast_to(F.mean(0, keepdims=True), F.shape))
    return quad(X0) + 0.5 * quad(Xz - X0)


def twohalf_numpy_reference(arr):
    """Closed-form standard and jackknife (two-half) fit of the linear 2-POI toy:
    A = 2 H_full - (H_A + H_B)/2 with half templates scaled x2, sandwich
    A^-1 (H_full + B_split) A^-1 (split_meat_reference). Returns (r_std,
    C_std, r_cf, C_curv, C_sand)."""
    data = arr["data"]
    V = data
    Tf = arr["sumw"].T
    TA = 2.0 * arr["folds"][:, 0, :].T
    TB = 2.0 * arr["folds"][:, 1, :].T

    def b(T):
        return np.einsum("bi,b,b->i", T, 1.0 / V, data)

    Hf = _fisher(Tf, V)
    A_cf = 2.0 * Hf - 0.5 * _fisher(TA, V) - 0.5 * _fisher(TB, V)
    b_cf = 2.0 * b(Tf) - 0.5 * b(TA) - 0.5 * b(TB)
    Ccurv = np.linalg.inv(A_cf)
    r_cf = np.linalg.solve(A_cf, b_cf)
    B = split_meat_reference(np.stack(arr["folds"], -1), data, V, r_cf)
    return (
        np.linalg.solve(Hf, b(Tf)),
        np.linalg.inv(Hf),
        r_cf,
        Ccurv,
        Ccurv @ (Hf + B) @ Ccurv,
    )


def _twohalf_fit(filename, outdir, debias):
    f = fit_toy(filename, outdir, *LINEAR_CHISQ, "--mcStatDebias", debias)
    _, grad, hess = f.loss_val_grad_hess()
    _, cov = f.edmval_cov(grad, hess)
    sand = None
    if debias == "kfold":
        sand = np.asarray(f.cov_twohalf_sandwich(hess))
    return f.x.numpy(), np.asarray(cov), sand


def test_twohalf_matches_numpy_reference(twohalf_toy):
    """rabbit's two-half point, curvature and sandwich equal the independent numpy
    jackknife (atol 1e-3); the standard fit equals the plain least squares."""
    r_std, C_std, r_cf, C_curv, C_sand = twohalf_numpy_reference(twohalf_toy["arrays"])
    x_std, Cr_std, _ = _twohalf_fit(twohalf_toy["fn"], twohalf_toy["out"], "none")
    x_cf, Cr_curv, Cr_sand = _twohalf_fit(
        twohalf_toy["fn"], twohalf_toy["out"], "kfold"
    )

    np.testing.assert_allclose(x_std, r_std, atol=1e-3)
    assert sigma(Cr_std) == pytest.approx(sigma(C_std), abs=1e-3)

    np.testing.assert_allclose(x_cf, r_cf, atol=1e-3)
    assert sigma(Cr_curv) == pytest.approx(sigma(C_curv), abs=1e-3)
    assert sigma(Cr_sand) == pytest.approx(sigma(C_sand), abs=1e-3)
    # the de-bias is active: the point moved away from the attenuated fit
    assert not np.allclose(x_cf, x_std, atol=1e-2)


# ---------------------------------------------------------------------------
# the objective: a jackknife of ordinary likelihoods
# ---------------------------------------------------------------------------


def _plain_objective(filename, outdir, *extra):
    """The Fitter `rabbit_fit.py filename -t 0 *extra` builds, at its default
    point with the data set (not minimized)."""
    options = (
        _driver()
        .make_parser()
        .parse_args([str(filename), "-o", str(outdir), "-t", "0", *extra])
    )
    indata = inputdata.FitInputData(str(filename), None)
    pm = ph.load_models([["Mu"]], indata, **vars(options))
    f = fitter.Fitter(indata, pm, options, do_blinding=False)
    f.defaultassign()
    f.set_nobs(indata.data_obs)
    return f


@pytest.mark.parametrize(
    "bbb", [["--noBinByBinStat"], ["--binByBinStatType", "gamma"]], ids=["nobbb", "bbb"]
)
@pytest.mark.parametrize(
    "systematic_type, sparse",
    [("log_normal", False), ("log_normal", True), ("normal", False), ("normal", True)],
    ids=["log_normal", "log_normal-sparse", "normal", "normal-sparse"],
)
@pytest.mark.parametrize("k", [2, 3, 8])
def test_objective_is_the_jackknife_of_ordinary_likelihoods(
    k, systematic_type, sparse, bbb, tmp_path
):
    """The de-biased objective is k L_full - (k-1)/k sum_r L_r, with L_full and
    L_r the ordinary (--mcStatDebias none) objectives of separate tensors: the
    full sample, and the events of all the folds but one with weights k/(k-1),
    nominal and variations alike. Loss, gradient and Hessian agree away from the
    nominal point; the constraints, in every term, add up to one of each since
    the weights add up to one. With (lite) bin-by-bin stat every term has the
    full-sample kstat, set here through the variances of the separate tensors;
    the compensator, which is not part of the jackknife, is subtracted."""
    nb = 12
    rng = np.random.default_rng(11)
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    x = np.linspace(-0.5, 0.5, nb)
    sig = split_into_folds(rng, rng.poisson(np.full(nb, 900.0)), k).astype(float)
    bkg = split_into_folds(rng, rng.poisson(np.full(nb, 300.0)), k).astype(float)
    # event-by-event noise in the variations: different in every fold
    sig_up = np.stack([rng.poisson(f * (1 + 0.2 * x)) for f in sig]).astype(float)
    bkg_up = np.stack([rng.poisson(f * (1 - 0.3 * x)) for f in bkg]).astype(float)
    bkg_down = np.stack([rng.poisson(f * (1 + 0.2 * x)) for f in bkg]).astype(float)
    data = rng.poisson(1200.0 * (1 + 0.05 * x)).astype(float)
    ntot = (sig + bkg).sum((0,))

    def write(name, scale=1.0, folded=False, select=None):
        """The tensor of all the folds (select None) or of all but one"""

        def h(folds, variances=None):
            if folded:
                return _fold_hist(ax, folds)
            v = folds.sum(0) if select is None else scale * folds[select].sum(0)
            return _hist1d(ax, v, variances)

        def nominal(folds):
            if folded or select is None:
                return h(folds)
            # the kstat of the full sample, (sum N)^2 / sum(sumw2), in every bin
            n = scale * (sig + bkg)[select].sum(0)
            return h(folds, folds.sum(0) * (n / ntot) ** 2)

        tw = TensorWriter(sparse=sparse, systematic_type=systematic_type)
        tw.add_channel([ax], "ch0")
        tw.add_data(_hist1d(ax, data), "ch0")
        kw = {"fold_axis": "mcfold"} if folded else {}
        tw.add_process(nominal(sig), "sig", "ch0", signal=True, **kw)
        tw.add_process(nominal(bkg), "bkg", "ch0", **kw)
        tw.add_systematic(h(sig_up), "one", "sig", "ch0", kfactor=0.7, **kw)
        tw.add_systematic(
            [h(bkg_up), h(bkg_down)],
            "pair",
            "bkg",
            "ch0",
            mirror=False,
            symmetrize="quadratic",
            **kw,
        )
        return _write(tw, tmp_path, name)

    names = ["sig", "one", "pairSymAvg", "pairSymDiff"]

    def derivatives(f):
        for n, v in zip(names, (1.1, 1.4, -0.8, 1.7)):
            _set_param(f, n, v)
        parms = [p.decode() if isinstance(p, bytes) else str(p) for p in f.parms]
        order = [parms.index(n) for n in names]
        val, g, h = (np.asarray(t) for t in f.loss_val_grad_hess())
        if f.mcstat_bb_vref is not None:
            with tf.GradientTape() as t:
                comp = f._compute_mcstat_bb_compensator()
            val = val - np.asarray(comp)
            g = g - np.asarray(t.gradient(comp, f.x))
            h = h - np.asarray(
                f._scalar_hessian("compensator", f._compute_mcstat_bb_compensator)
            )
        return float(val), g[order], h[np.ix_(order, order)]

    got = derivatives(
        _plain_objective(
            write("folds.hdf5", folded=True), tmp_path, "--mcStatDebias", "kfold", *bbb
        )
    )
    plain = ("--mcStatDebias", "none", *bbb)
    terms = [(k, _plain_objective(write("full.hdf5"), tmp_path, *plain))]
    for f in range(k):
        select = [i for i in range(k) if i != f]
        fn = write(f"without_{f}.hdf5", scale=k / (k - 1.0), select=select)
        terms.append((-(k - 1.0) / k, _plain_objective(fn, tmp_path, *plain)))
    parts = [(w, derivatives(f)) for w, f in terms]
    for i, g in enumerate(got):
        ref = sum(w * p[i] for w, p in parts)
        size = sum(abs(w) * np.max(np.abs(p[i])) for w, p in parts)
        np.testing.assert_allclose(g, ref, rtol=0, atol=1e-11 * size)
    # the de-biasing is not a small effect on these templates' curvature
    assert np.abs(got[2] / parts[0][1][2] - 1.0).max() > 0.02


# ---------------------------------------------------------------------------
# k-fold U-statistic curvature
# ---------------------------------------------------------------------------


def test_kfold_fisher_curvature_matches_ustatistic(tmp_path_factory):
    """--mcStatDebias kfold --covMode fisher curvature on the k=4 fold toy equals
    the numpy complete pairwise U-statistic A_k (rtol 1e-4)."""
    k = 4
    path = tmp_path_factory.mktemp("mcstat_kfold")
    fn, arr = make_twohalf_toy(path, k=k)
    f = fit_toy(
        fn, path, *LINEAR_CHISQ, "--mcStatDebias", "kfold", "--covMode", "fisher"
    )
    _, _, hess = f.loss_val_grad_hess()
    curv = np.asarray(f.fisher_curvature(hess))

    ref = kfold_ustatistic(
        [arr["folds"][:, i, :].T.astype(float) for i in range(k)], arr["data"]
    )
    assert f.n_folds == k
    np.testing.assert_allclose(curv, ref, rtol=1e-4)


def _ustatistic_sigma_median(k, ntoy, seed):
    """Median sigma(dif) from the U-statistic curvature over `ntoy` fresh MC
    realizations of the degenerate toy split into k folds (pure numpy)."""
    rng = np.random.default_rng(seed)
    base = degenerate_toy_arrays()
    sig = []
    for _ in range(ntoy):
        sumw = [rng.poisson(n) for n in base["n_true"]]
        folds = [split_into_folds(rng, c, k) for c in sumw]  # [2][k, nb]
        Ti = [np.stack([folds[0][i], folds[1][i]], 1).astype(float) for i in range(k)]
        v = DDIF @ np.linalg.inv(kfold_ustatistic(Ti, base["data"])) @ DDIF
        if v > 0:
            sig.append(np.sqrt(v))
    return np.median(sig)


def _fold_split_moments(counts, V, k, u):
    """Mean and variance of u^T A_k u over random k-fold splits of one fixed MC
    sample of unit-weight events (counts [nbins, nparams]), in closed form.

    Mean: the continuous-M curvature u^T (F_full - M) u of that sample, with
    M = diag(sum_b counts[b, j] / V_b) as in make_mcstat_moment_toy. A_k sums
    the cross-fold event pairs; two distinct events land in different folds
    with probability (k-1)/k, which the factor k/(k-1) undoes.
    Variance: 2/(k-1) sum_b [(sum_j n_bj u_j^2)^2 - sum_j n_bj u_j^4] / V_b^2.
    This is exact because the indicators "e and e' in different folds" are
    pairwise uncorrelated, also for two pairs that share an event.
    """
    n = counts.astype(float)
    M = np.diag(np.sum(n / V[:, None], axis=0))
    mean = u @ (_fisher(n, V) - M) @ u
    var = 2.0 / (k - 1) * np.sum(((n @ u**2) ** 2 - n @ u**4) / V**2)
    return mean, var


def test_kfold_ustatistic_unbiased_and_variance_reducing():
    """The U-statistic curvature is unbiased, and its scatter shrinks with k
    towards the continuous-M floor.

    * Over 1000 random k-fold splits of one MC sample, u^T A_k u has the mean
      and variance of _fold_split_moments (k = 2, 4, 8, 16; three directions
      u). The variance over MC samples is therefore that of the continuous-M
      curvature plus a term that falls as 1/(k-1).
    * Over an ensemble (300 fresh MC realizations per k, fixed seeds) the
      median sigma(dif) is within 0.02 of sigma_inf for k = 4, 8, 16.

    The k dependence is checked at a fixed sample on purpose. Between
    independent ensembles the RMS of sigma(dif) changes by a few percent per
    step in k, within the noise of 300 toys, and a single toy with a nearly
    singular A_k reverses the order (numpy 2.5's Generator.multinomial stream
    produces one at k = 8).
    """
    base = degenerate_toy_arrays()
    counts, V = base["sumw"].T.astype(np.int64), base["data"]
    rng = np.random.default_rng(1)
    nsplit = 1000
    # 5 standard errors, on the mean and on the variance: the relative standard
    # error of a variance over nsplit near-Gaussian values is sqrt(2 / nsplit)
    tol = 5.0 * np.sqrt(2.0 / nsplit)
    for k in (2, 4, 8, 16):
        A = np.empty((nsplit, 2, 2))
        for r in range(nsplit):
            folds = np.stack([split_into_folds(rng, c, k) for c in counts.T], -1)
            A[r] = kfold_ustatistic(list(folds.astype(float)), V)  # [k][nb, 2]
        for u in (DDIF, np.array([1.0, 0.0]), np.array([1.0, 1.0]) / np.sqrt(2.0)):
            c = np.einsum("i,rij,j->r", u, A, u)
            mean, var = _fold_split_moments(counts, V, k, u)
            pull = (c.mean() - mean) / np.sqrt(var / nsplit)
            ratio = c.var(ddof=1) / var
            assert abs(pull) < 5.0, f"k={k}, u={u}: mean off by {pull:.1f} sigma"
            assert abs(ratio - 1) < tol, f"k={k}, u={u}: variance ratio {ratio:.3f}"

    sinf = sigma(np.linalg.inv(_fisher(base["n_true"].T, base["data"])))
    for k in (4, 8, 16):
        med = _ustatistic_sigma_median(k, ntoy=300, seed=100 + k)
        assert abs(med - sinf) < 0.02, f"k={k}: median {med} vs sigma_inf {sinf}"


def test_twohalf_with_bblite_inflates_tilt(tmp_path):
    """two-half + BB-lite on the k=2 split-logk toy: the de-biased fit converges
    PD and its sandwich uncertainty on the folded 'tilt' systematic exceeds the
    un-de-biased one."""
    fn = make_folded_syst_toy(tmp_path, k=2, split=True)
    common = ("--chisqFit", "--allowNegativeParam", "--mcStatDebias")

    f0 = fit_toy(fn, tmp_path, *common, "none")
    _, g0, h0 = f0.loss_val_grad_hess()
    _, cov0 = f0.edmval_cov(g0, h0)
    sig0 = np.sqrt(np.diag(np.asarray(cov0)))

    f1 = fit_toy(fn, tmp_path, *common, "kfold")
    _, g1, h1 = f1.loss_val_grad_hess()
    eig = np.linalg.eigvalsh(h1.numpy())
    gmax = float(np.max(np.abs(g1.numpy())))
    S1 = np.asarray(f1.cov_twohalf_sandwich(h1, "observed"))

    itilt = list(f1.parms.astype(str)).index("tilt")
    assert np.all(eig > 0), f"Hessian not PD: eigenvalues {eig}"
    assert gmax < 1e-3, f"not converged: max|grad| = {gmax}"
    assert np.sqrt(S1[itilt, itilt]) > sig0[itilt], (
        f"two-half should inflate the tilt uncertainty: {sig0[itilt]} -> "
        f"{np.sqrt(S1[itilt, itilt])}"
    )


# ---------------------------------------------------------------------------
# sparse-mode fold storage == dense
# ---------------------------------------------------------------------------

SPARSE_TOYS = {
    # folded process, shared (unfolded) systematic: sparse per-fold yield path
    "folded_process": lambda path, sparse: make_folded_process_toy(
        path, k=4, sparse=sparse, nbins=40, seed=13
    ),
    # folded process AND folded (split-logk) systematic: sparse exp(delta.theta)
    "split_logk": lambda path, sparse: make_folded_syst_toy(
        path,
        k=4,
        sparse=sparse,
        split=True,
        nbins=40,
        nominal_range=(900.0, 1100.0),
        seed=21,
    ),
}


def _kfold_fisher_fit(filename, outdir):
    f = fit_toy(
        filename,
        outdir,
        *LINEAR_CHISQ,
        "--mcStatDebias",
        "kfold",
        "--covMode",
        "fisher",
    )
    _, _, hess = f.loss_val_grad_hess()
    bread = f.fisher_curvature(hess)
    sand = np.asarray(f.cov_twohalf_sandwich(bread, "fisher"))
    return f.indata.sparse, f.x.numpy(), np.asarray(bread), sand


@pytest.mark.parametrize("toy", sorted(SPARSE_TOYS))
def test_sparse_fold_debias_equals_dense(toy, tmp_path):
    """k=4 kfold/fisher on the same toy written sparse and dense: identical
    de-biased point, fisher curvature and sandwich (rtol 1e-6)."""
    build = SPARSE_TOYS[toy]
    is_sp, x_sp, b_sp, S_sp = _kfold_fisher_fit(build(tmp_path, True), tmp_path)
    is_de, x_de, b_de, S_de = _kfold_fisher_fit(build(tmp_path, False), tmp_path)
    assert is_sp and not is_de
    np.testing.assert_allclose(x_sp, x_de, rtol=1e-6)
    np.testing.assert_allclose(b_sp, b_de, rtol=1e-6)
    np.testing.assert_allclose(S_sp, S_de, rtol=1e-6)


# ---------------------------------------------------------------------------
# any k (odd k), additive systematics, sparse storage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("k", [2, 3, 5, 8, 11])
def test_any_k_matches_numpy(k, sparse, tmp_path):
    """Any k >= 2, odd included. For a linear chisq fit the Hessian of the
    objective, k L_full - (k-1)/k sum_r L_r, is exactly the k-fold U-statistic
    U = k/(k-1) sum_{f != g} J_f^T D J_g of the fold templates J_f, in either
    covMode; the replicas average to the full template J, so the point solves
    U x = J^T D y."""
    fn, arr = make_small_fold_toy(tmp_path, k, sparse=sparse)
    F = np.stack(arr["folds"], -1)  # [k, nb, 2]
    y = arr["data"]
    U = kfold_ustatistic(list(F), y)
    J = F.sum(0)
    np.testing.assert_allclose(replicas(F).mean(0), J)
    x_ref = np.linalg.solve(U, J.T @ (y / y))
    Ui = np.linalg.inv(U)
    ref = Ui @ (_fisher(J, y) + split_meat_reference(F, y, y, x_ref)) @ Ui

    for mode in ("observed", "fisher"):
        f = fit_toy(
            fn, tmp_path, *LINEAR_CHISQ, "--mcStatDebias", "kfold", "--covMode", mode
        )
        _, _, h = f.loss_val_grad_hess()
        np.testing.assert_allclose(f.x.numpy(), x_ref, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(h), U, rtol=1e-8)
        A = np.asarray(f.fisher_curvature(h)) if mode == "fisher" else np.asarray(h)
        np.testing.assert_allclose(A, U, rtol=1e-8)
        S = np.asarray(f.cov_twohalf_sandwich(A, covMode=mode))
        np.testing.assert_allclose(S, ref, rtol=1e-6)


@pytest.mark.parametrize("expect", [1.0, 2.0])
def test_kfold_fisher_shared_additive_systematic(expect, tmp_path):
    """A SHARED additive ('normal') systematic is split evenly over the raw folds
    (1/k each, so the folds sum to the full variation); the U-statistic must then
    treat it as MC-stat-exempt. The full variation per fold used to over-count the
    systematic's curvature by k (off-diagonal) and k^2 (diagonal). With
    --expectSignal != 1 the variation also carries the rnorm_init factor."""
    k = 4
    fn, arr = make_small_fold_toy(tmp_path, k, systematic_type="normal", syst=1)
    y = arr["data"]
    f = fit_toy(
        fn,
        tmp_path,
        *LINEAR_CHISQ,
        "--mcStatDebias",
        "kfold",
        "--covMode",
        "fisher",
        "--expectSignal",
        "flat",
        str(expect),
        "--expectSignal",
        "step",
        str(expect),
    )
    _, _, h = f.loss_val_grad_hess()
    Ti = [
        np.stack([arr["folds"][0][i], arr["folds"][1][i], expect * arr["svar"] / k], 1)
        for i in range(k)
    ]
    U = kfold_ustatistic(Ti, y)
    U[2, 2] += 1.0  # unit Gaussian constraint of s0
    np.testing.assert_allclose(np.asarray(f.fisher_curvature(h)), U, rtol=1e-8)


def test_sparse_fold_storage_follows_norm_sparsity(tmp_path):
    """In sparse mode the fold templates are stored as [k, nnz] values on the
    sparsity pattern of the nominal norm, not densified to [k, nbins, nproc]."""
    import h5py

    k = 4
    rng = np.random.default_rng(1)
    nb, nproc = 120, 6
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=True)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, np.full(nb, 100.0)), "ch0")
    for p in range(nproc):
        counts = np.zeros(nb, dtype=int)
        lo = p * nb // nproc
        counts[lo : lo + nb // nproc] = rng.poisson(50.0, nb // nproc)
        tw.add_process(
            _fold_hist(ax, split_into_folds(rng, counts, k).astype(float)),
            f"p{p}",
            "ch0",
            signal=True,
            fold_axis="mcfold",
        )
    fn = _write(tw, tmp_path, "sparse_folds.hdf5")
    with h5py.File(fn) as h5:
        nnz = h5["hnorm_sparse"]["values"].shape[0]
        folds = h5["hnorm_folds"]
        assert folds.attrs["original_shape"].tolist() == [k, nnz]
        assert nnz <= nb  # one process per bin
    indata = inputdata.FitInputData(fn, None)
    np.testing.assert_allclose(
        np.asarray(indata.norm_folds).sum(0), np.asarray(indata.norm.values)
    )


def _read_logk(fn):
    """(process names, syst names, hlogk [nbins, nproc, nsyst], hlogk_folds
    [k, nbins, nproc, nsyst]) of a symmetric dense tensor ([..., 2, nsyst] of an
    asymmetric one)."""
    import h5py

    def read(d):
        return d[...].reshape(d.attrs["original_shape"])

    def names(d):
        return [x.decode() if isinstance(x, bytes) else x for x in d[...]]

    with h5py.File(fn) as h5:
        logk_folds = read(h5["hlogk_folds"]) if "hlogk_folds" in h5 else None
        return names(h5["hprocs"]), names(h5["hsysts"]), read(h5["hlogk"]), logk_folds


@pytest.mark.parametrize("symmetrize", ["linear", "quadratic"])
def test_folded_pair_split_symmetrization(symmetrize, tmp_path):
    """A folded up/down pair with the 'linear'/'quadratic' symmetrization is split
    into SymAvg and SymDiff in every leave-one-out sample, as for the full pair:
    SymAvg = (lu + ld) / 2 and SymDiff = c (lu - ld) / 2 (c = sqrt(3) for
    quadratic) with lu = log(up/n), ld = -log(down/n) of that sample. The full
    systematics are those of the pair without folds."""
    k, nb = 4, 30
    rng = np.random.default_rng(3)
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    folds = split_into_folds(rng, rng.poisson(np.full(nb, 2000.0)), k).astype(float)
    w = 1.0 + 0.2 * (np.linspace(0.0, 1.0, nb) - 0.5)
    up = np.stack([rng.poisson(f * w) for f in folds]).astype(float)
    down = np.stack([rng.poisson(f / w**0.5) for f in folds]).astype(float)

    fns = {}
    for folded in (True, False):
        tw = TensorWriter()
        tw.add_channel([ax], "ch0")
        tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
        tw.add_process(_fold_hist(ax, folds), "sig", "ch0", fold_axis="mcfold")
        if folded:
            pair = [_fold_hist(ax, up), _fold_hist(ax, down)]
            kwargs = {"fold_axis": "mcfold"}
        else:
            pair = [_hist1d(ax, up.sum(0)), _hist1d(ax, down.sum(0))]
            kwargs = {}
        tw.add_systematic(
            pair, "pair", "sig", "ch0", mirror=False, symmetrize=symmetrize, **kwargs
        )
        fns[folded] = _write(tw, tmp_path, f"pair_{symmetrize}_{folded}.hdf5")

    _, systs, logk, logk_folds = _read_logk(fns[True])
    _, systs_ref, logk_ref, _ = _read_logk(fns[False])
    assert systs == systs_ref
    assert sorted(systs) == ["pairSymAvg", "pairSymDiff"]
    np.testing.assert_allclose(logk, logk_ref, rtol=1e-12)

    c = np.sqrt(3.0) if symmetrize == "quadratic" else 1.0
    n = leave_one_out(folds)
    lu, ld = np.log(leave_one_out(up) / n), -np.log(leave_one_out(down) / n)
    iavg, idiff = systs.index("pairSymAvg"), systs.index("pairSymDiff")
    np.testing.assert_allclose(logk_folds[:, :, 0, iavg], 0.5 * (lu + ld), rtol=1e-10)
    np.testing.assert_allclose(
        logk_folds[:, :, 0, idiff], 0.5 * c * (lu - ld), rtol=1e-10
    )


@pytest.mark.parametrize("k", [2, 3, 5])
@pytest.mark.parametrize(
    "symmetrize, kfactor, as_difference, systematic_type",
    [
        ("mirror", 1.0, False, "log_normal"),
        ("mirror", 0.4, True, "log_normal"),
        ("average", 2.5, False, "log_normal"),
        ("conservative", 1.0, False, "log_normal"),
        ("linear", 0.4, True, "log_normal"),
        ("quadratic", 1.7, False, "log_normal"),
        (None, 0.6, False, "log_normal"),
        ("mirror", 0.4, False, "normal"),
        ("average", 1.0, True, "normal"),
        (None, 1.0, False, "normal"),
    ],
)
def test_split_logk_is_that_of_the_leave_one_out_samples(
    symmetrize, kfactor, as_difference, systematic_type, k, tmp_path
):
    """The split logk [r] of a folded systematic is the logk the writer gives the
    same systematic, with the same options, when only the events of
    leave-one-out sample r are there: all the folds but fold k - 1 - r. The full
    logk is that of all the events."""
    nb = 7
    rng = np.random.default_rng(19)
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    x = np.linspace(-0.5, 0.5, nb)
    folds = split_into_folds(rng, rng.poisson(np.full(nb, 900.0)), k).astype(float)
    up = np.stack([rng.poisson(f * (1.05 + 0.2 * x)) for f in folds]).astype(float)
    down = np.stack([rng.poisson(f * (0.93 + 0.1 * x)) for f in folds]).astype(float)
    if as_difference:
        up, down = up - folds, down - folds

    def logk(name, keep=None):
        def h(values):
            if keep is None:
                return _fold_hist(ax, values)
            return _hist1d(ax, values[keep].sum(0), variances=folds[keep].sum(0))

        kw = {"fold_axis": "mcfold"} if keep is None else {}
        tw = TensorWriter(systematic_type=systematic_type)
        tw.add_channel([ax], "ch0")
        tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
        tw.add_process(h(folds), "sig", "ch0", **kw)
        if symmetrize == "mirror":
            varied, opts = h(up), {}
        else:
            varied = [h(up), h(down)]
            opts = {"mirror": False, "symmetrize": symmetrize}
        tw.add_systematic(
            varied,
            "syst",
            "sig",
            "ch0",
            kfactor=kfactor,
            as_difference=as_difference,
            **opts,
            **kw,
        )
        return _read_logk(_write(tw, tmp_path, name))

    _, systs, full, split = logk("folded.hdf5")
    assert split.shape == (k, *full.shape)
    _, systs_ref, ref, _ = logk("all.hdf5", list(range(k)))
    assert systs == systs_ref
    np.testing.assert_allclose(full, ref, rtol=1e-12)
    for r in range(k):
        keep = [f for f in range(k) if f != k - 1 - r]
        _, systs_ref, ref, _ = logk(f"sample{r}.hdf5", keep)
        assert systs == systs_ref
        np.testing.assert_allclose(split[r], ref, rtol=1e-10, atol=1e-14)
        scale = 1.0 if systematic_type == "log_normal" else (k - 1.0) / k
        assert np.abs(split[r] - scale * full).max() > 1e-3


def test_split_logk_of_single_folds_is_refused_for_more_than_two(tmp_path):
    """For k > 2 the split logk used to be written per single fold, which the
    jackknife cannot use: an input without the attribute that tells them apart
    is refused. For k = 2 the two are the same, and such an input is read."""
    import h5py

    for k, sparse in ((2, False), (4, False), (4, True)):
        fn = make_folded_syst_toy(tmp_path, k=k, sparse=sparse, nbins=6)
        assert inputdata.FitInputData(fn, None).mcstat_fold_k == k
        with h5py.File(fn, "r+") as h5:
            assert h5.attrs["mcstat_fold_logk"] == "leave_one_out"
            del h5.attrs["mcstat_fold_logk"]
        if k == 2:
            inputdata.FitInputData(fn, None)
        else:
            with pytest.raises(RuntimeError, match="Rewrite it"):
                inputdata.FitInputData(fn, None)
    # without folded systematics there is nothing to tell apart
    fn = make_folded_process_toy(tmp_path, k=4, nbins=6)
    with h5py.File(fn, "r+") as h5:
        h5.attrs.pop("mcstat_fold_logk", None)
    inputdata.FitInputData(fn, None)


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("symmetrize", ["linear", "quadratic"])
def test_folded_pair_split_symmetrization_sparse_equals_dense(symmetrize, k, tmp_path):
    """The SymAvg and SymDiff systematics of a folded linear/quadratic pair give
    the same replica predictions with sparse storage (delta against the full
    logk) as with dense storage (logk of each leave-one-out sample)."""
    nb = 12
    rng = np.random.default_rng(9)
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    folds = split_into_folds(rng, rng.poisson(np.full(nb, 500.0)), k).astype(float)
    w = 1.0 + 0.2 * (np.linspace(0.0, 1.0, nb) - 0.5)
    up = np.stack([rng.poisson(f * w) for f in folds]).astype(float)
    down = np.stack([rng.poisson(f / w**0.5) for f in folds]).astype(float)
    preds = []
    for sparse in (False, True):
        tw = TensorWriter(sparse=sparse)
        tw.add_channel([ax], "ch0")
        tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
        tw.add_process(
            _fold_hist(ax, folds), "sig", "ch0", signal=True, fold_axis="mcfold"
        )
        tw.add_systematic(
            [_fold_hist(ax, up), _fold_hist(ax, down)],
            "pair",
            "sig",
            "ch0",
            mirror=False,
            symmetrize=symmetrize,
            fold_axis="mcfold",
        )
        name = f"pair_{symmetrize}_{'sp' if sparse else 'de'}.hdf5"
        f = _fold_fitter(_write(tw, tmp_path, name), tmp_path)
        _set_param(f, "pairSymAvg", 1.5)
        _set_param(f, "pairSymDiff", -2.0)
        preds.append(np.asarray(f._compute_replica_yields()))
    assert np.abs(preds[0] / replicas(folds) - 1.0).max() > 0.02
    np.testing.assert_allclose(preds[1], preds[0], rtol=1e-10)


def test_folded_syst_has_no_fold_structure_where_the_process_has_none(tmp_path):
    """In the bins a folded process is written without fold structure (here a
    negative fold), and everywhere for an MC-stat-exempt process, a folded
    systematic gets the full logk in every leave-one-out sample, so that the
    replicas stay the full prediction at any value of the nuisance. So do all samples when one
    sample has too few effective MC events (here cancelling weights) or
    an undefined ratio. Everywhere else the
    samples have their own, also where one fold cancels or is empty."""
    k, nb, bad, low, empty = 4, 20, 7, 12, 15
    rng = np.random.default_rng(5)
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    axf = hist.axis.IntCategory(list(range(k)), name="mcfold")
    folds = split_into_folds(rng, rng.poisson(np.full(nb, 1000.0)), k).astype(float)
    folds[0, bad] = -5.0  # negative weights
    up = np.stack([rng.poisson(np.abs(f) * 1.05) * np.sign(f) for f in folds]).astype(
        float
    )

    def fold_hist(values, variances):
        h = hist.Hist(ax, axf, storage=hist.storage.Weight())
        h.view()["value"] = values.T
        h.view()["variance"] = variances.T
        return h

    tw = TensorWriter()
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, np.abs(folds).sum(0)), "ch0")
    variances = np.abs(folds)
    # all the events in fold 0 but a near-cancellation in fold 1 (kstat
    # 0.25 / 100), which is all that the sample without fold 0 has
    folds[1, low], folds[2:, low] = 0.5, 0.0
    variances[1, low], variances[2:, low] = 100.0, 0.0
    # all the events in fold 0: the sample without it is empty
    folds[1:, empty] = variances[1:, empty] = 0.0
    up[1:, empty] = up[2:, low] = 0.0
    tw.add_process(fold_hist(folds, variances), "neg", "ch0", fold_axis="mcfold")
    # MC-stat-exempt: no MC-stat variance at all
    tw.add_process(
        fold_hist(np.abs(folds), 0 * folds), "exempt", "ch0", fold_axis="mcfold"
    )
    for proc in ("neg", "exempt"):
        tw.add_systematic(
            fold_hist(np.abs(up) if proc == "exempt" else up, np.abs(up)),
            f"tilt_{proc}",
            proc,
            "ch0",
            fold_axis="mcfold",
        )
    procs, systs, logk, logk_folds = _read_logk(_write(tw, tmp_path, "flat.hdf5"))

    ineg, iexempt = procs.index("neg"), procs.index("exempt")
    isyst = systs.index("tilt_neg")
    # the variation of each sample; the last one lacks fold 0
    with np.errstate(invalid="ignore"):
        ref = np.log(leave_one_out(up) / leave_one_out(folds))
    # the flattened bin: every sample the full logk; elsewhere they differ
    ref[:, bad] = logk[bad, ineg, isyst]
    # One low-count or empty sample shares the slope across the bin.
    ref[:, low] = logk[low, ineg, isyst]
    ref[:, empty] = logk[empty, ineg, isyst]
    np.testing.assert_allclose(logk_folds[:, :, ineg, isyst], ref, rtol=1e-10)
    others = ~np.isin(np.arange(nb), [bad, low, empty])
    assert np.all(np.ptp(logk_folds[:, others, ineg, isyst], axis=0) > 0)
    # the exempt process: every bin the full logk
    isyst = systs.index("tilt_exempt")
    np.testing.assert_allclose(
        logk_folds[:, :, iexempt, isyst],
        np.broadcast_to(logk[:, iexempt, isyst], (k, nb)),
        rtol=1e-12,
    )


def test_empty_fold_keeps_its_additive_variation(tmp_path):
    """An additive (normal) variation of an empty fold is part of the full one
    (e.g. events migrating into the bin), so it is kept and the folds sum to
    the full variation; it is dropped only where the full template is empty,
    as for the full logk."""
    ax = hist.axis.Regular(2, 0.0, 1.0, name="x")
    folds = np.array([[0.0, 0.0], [10.0, 0.0]])
    up = np.array([[2.0, 1.0], [12.0, 1.0]])
    tw = TensorWriter(systematic_type="normal")
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, np.array([10.0, 1.0])), "ch0")
    tw.add_process(_fold_hist(ax, folds), "sig", "ch0", fold_axis="mcfold")
    tw.add_systematic(_fold_hist(ax, up), "mig", "sig", "ch0", fold_axis="mcfold")
    _, _, logk, logk_folds = _read_logk(_write(tw, tmp_path, "empty_normal.hdf5"))
    np.testing.assert_allclose(logk[:, 0, 0], [4.0, 0.0])
    np.testing.assert_allclose(logk_folds[:, :, 0, 0], [[2.0, 0.0], [2.0, 0.0]])


@pytest.mark.parametrize("systematic_type", ["log_normal", "normal"])
def test_low_kstat_fold_keeps_the_full_relative_variation(systematic_type, tmp_path):
    """A fold below the writer's kstat floor takes the full relative variation:
    for log_normal the full logk, for the additive normal form the full
    variation times the fold's share of the nominal. Folds [40, 10], fold 0 one
    event of weight 30 plus 10 unit-weight ones (kstat 1.8), and a +10%
    variation: the additive fold variations are [4, 1] and add up to the full 5
    (an even split would give [2.5, 1])."""
    ax = hist.axis.Regular(1, 0.0, 1.0, name="x")
    axf = hist.axis.IntCategory([0, 1], name="mcfold")
    folds = np.array([[40.0], [10.0]])

    def fold_hist(values, variances):
        h = hist.Hist(ax, axf, storage=hist.storage.Weight())
        h.view()["value"] = values.T
        h.view()["variance"] = variances.T
        return h

    variances = np.array([[30.0**2 + 10.0], [10.0]])
    tw = TensorWriter(systematic_type=systematic_type)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
    tw.add_process(fold_hist(folds, variances), "sig", "ch0", fold_axis="mcfold")
    tw.add_systematic(
        fold_hist(1.1 * folds, 1.21 * variances), "up", "sig", "ch0", fold_axis="mcfold"
    )
    fn = _write(tw, tmp_path, f"low_kstat_share_{systematic_type}.hdf5")
    _, _, logk, logk_folds = _read_logk(fn)
    if systematic_type == "normal":
        np.testing.assert_allclose(logk[0, 0, 0], 5.0, rtol=1e-12)
        np.testing.assert_allclose(logk_folds[:, 0, 0, 0], [4.0, 1.0], rtol=1e-12)
    else:
        np.testing.assert_allclose(logk_folds[:, 0, 0, 0], np.log(1.1), rtol=1e-12)


# ---------------------------------------------------------------------------
# bin-by-bin stat: separately profiled jackknife terms, compensator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exempt", [False, True], ids=["all-mc", "zerovar"])
@pytest.mark.parametrize("k", [2, 4, 5])
def test_jackknife_terms_are_separately_profiled(k, exempt, tmp_path):
    """With bin-by-bin stat each jackknife term is its own profiled likelihood
    at the full-sample kstat. For a chisq fit with normal-additive bin-by-bin
    stat the profile of a term is exactly (y - n_X)^2 / (2 V), V = y + sigma^2,
    so the de-biased curvature is sum_X c_X J_X^T J_X / V: the noise floor is
    removed with the profiled weight 1/V. Sharing the full-sample beta instead
    weighted the replicas' MC deviations by 1/y (docs/mcstat/RESULTS.md §9u)."""
    fn, arr = make_small_fold_toy(tmp_path, k, exempt=exempt)
    args = ["--chisqFit", "--allowNegativeParam", "--mcStatDebias", "kfold"]
    f = fit_toy(fn, tmp_path, *args, "--binByBinStatType", "normal-additive")
    y = arr["data"]
    F = np.stack(arr["folds"], -1)  # [k, nb, 2]
    Tf = F.sum(0)
    V = y + Tf.sum(1)  # unit weights: sumw2 = sumw; the exempt process has none
    w_full, w_loo = f.jackknife_weights
    assert w_full - k * w_loo == pytest.approx(1.0)
    H_ref = w_full * _fisher(Tf, V) - w_loo * sum(_fisher(T, V) for T in replicas(F))
    _, _, h = f.loss_val_grad_hess()
    np.testing.assert_allclose(np.asarray(h)[:2, :2], H_ref, rtol=1e-8)


def make_exact_fold_toy(path, rho=0.5):
    """Two processes whose k = 2 folds are EXACT halves of the true templates,
    each fold claiming the MC variance rho * N / 2 (as weighted MC would): the
    template noise the jackknife removes is absent, so what is left is the
    jackknife's limit, the bin-by-bin stat likelihood at the true templates."""
    nb = SMALL_NBINS
    n = np.stack([np.full(nb, 400.0), np.linspace(100.0, 700.0, nb)])
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=False)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, n.sum(0)), "ch0")
    axf = hist.axis.IntCategory([0, 1], name="mcfold")
    for name, t in zip(("flat", "step"), n):
        h = hist.Hist(ax, axf, storage=hist.storage.Weight())
        for i in range(2):
            h.view()["value"][:, i] = t / 2
            h.view()["variance"][:, i] = rho * t / 2
        tw.add_process(h, name, "ch0", signal=True, fold_axis="mcfold")
    return _write(tw, path, f"exact_folds_{rho}.hdf5"), n


@pytest.mark.parametrize(
    "bbb",
    [
        [
            "--binByBinStatType",
            "normal-multiplicative",
            "--binByBinStatMode",
            "full",
        ],
        ["--binByBinStatType", "normal-additive", "--binByBinStatDynamic"],
    ],
    ids=["nmult-full", "nadd-dynamic"],
)
def test_fold_compensator_unbiases_the_jackknife_limit(bbb, tmp_path):
    """Where the bin-by-bin stat variance moves with the parameters, the
    profile's -r^2 dV / (2 V^2) has mean -D dV / (2 V^2) once the jackknife has
    removed the template noise (E[r^2] = D): a bias of its own, large along
    weakly constrained directions. The compensator 1/2 sum D (1/V_ref - 1/V)
    cancels it at any point. With exact fold templates the jackknife limit is
    reached exactly, and for chisq with normal bin-by-bin stat the score is
    quadratic and separable in the data, so its mean over y ~ N(mu, D) is the
    average over y = mu +- sqrt(D): it must vanish at the truth."""
    fn, n = make_exact_fold_toy(tmp_path)
    args = ["--chisqFit", "--allowNegativeParam", "--mcStatDebias", "kfold"]
    f = fit_toy(fn, tmp_path, *args, *bbb)
    theta0 = np.array([1.3, 0.7])
    mu = theta0 @ n
    f.x.assign(theta0)
    grads = []
    for sign in (1.0, -1.0):
        f.set_nobs(tf.constant(mu + sign * np.sqrt(mu)), variances=tf.constant(mu))
        grads.append(np.asarray(f.loss_val_grad()[1]))
    scale = np.abs(grads[0]).max()
    np.testing.assert_allclose(0.5 * (grads[0] + grads[1]), 0.0, atol=1e-9 * scale)
    # without it the mean score is the compensator's gradient, which is not small
    with tf.GradientTape() as t:
        c = f._compute_mcstat_bb_compensator()
    g_comp = np.asarray(t.gradient(c, f.x))
    assert np.abs(g_comp).max() > 1e-3 * scale


# ---------------------------------------------------------------------------
# per-fold variances: writer, split-contrast meat, Gauss-Newton terms
# ---------------------------------------------------------------------------


def test_writer_stores_per_fold_variances(tmp_path):
    """The per-fold MC-stat variances are stored next to the fold templates
    (the fold histograms' variances); processes without folds get zero."""
    fn, arr = make_small_fold_toy(tmp_path, 3, exempt=True)
    ind = inputdata.FitInputData(fn, None)
    v = np.asarray(ind.sumw2_folds)
    nb = SMALL_NBINS
    for p in range(2):
        np.testing.assert_allclose(v[:, :nb, p], arr["folds"][p])  # unit weights
    np.testing.assert_array_equal(v[:, :nb, 2], 0.0)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("k", [2, 4])
def test_split_meat_matches_the_closed_form(k, sparse, tmp_path):
    """The split-contrast meat: X(F) = d^2 L_cf / dx dF, the mixed derivative
    with respect to the fold templates F, at the realized split z and at the
    mean split 0 (every fold the fold mean), L = X(0), Q = X(z) - X(0),
    B_split = L C L^T + 1/2 Q C Q^T with C = diag(v) - v v^T / sum(v) the
    covariance of F given the full sample. For chisq with normal-additive
    bin-by-bin stat each separately profiled term is exactly
    (y - n_r)^2 / (2V), so X is analytic. The Hessian-free rows agree."""
    fn, arr = make_small_fold_toy(tmp_path, k, sparse=sparse)
    args = ["--chisqFit", "--allowNegativeParam", "--mcStatDebias", "kfold"]
    f = fit_toy(fn, tmp_path, *args, "--binByBinStatType", "normal-additive")
    y = arr["data"]
    F = np.stack(arr["folds"], -1)  # [k, nb, 2]
    V = y + F.sum((0, 2))
    B_ref = split_meat_reference(F, y, V, f.x.numpy()[:2])
    B = np.asarray(f.mcstat_split_meat())[:2, :2]
    np.testing.assert_allclose(B, B_ref, rtol=1e-8)
    rows = np.eye(int(f.x.shape[0]))[:2]
    np.testing.assert_allclose(
        np.asarray(f.mcstat_split_meat_rows(rows))[:, :2], B_ref, rtol=1e-8
    )


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_writer_keeps_the_folds_consistent_with_the_clipped_template(sparse, tmp_path):
    """add_process clips a template at zero (unless allow_negative_expectation);
    the folds must keep summing to the stored full template, and no fold (so no
    replica) may be negative: bins with a negative fold are written
    without fold structure (folds = clipped full / k, no split variance), the
    same in dense and sparse mode. A folded process without any MC-stat variance
    is MC-stat-exempt, and `variances=` scales the per-fold variances by the
    factor it applies to the full template's own variances."""
    nb, k = 6, 2
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    axf = hist.axis.IntCategory(list(range(k)), name="mcfold")
    vals = np.array(
        [[5.0, 4.0], [-1.0, 3.0], [-2.0, 1.0], [2.0, 2.0], [0.0, 0.0], [3.0, 1.0]]
    )
    tw = TensorWriter(sparse=sparse)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, np.full(nb, 10.0)), "ch0")
    h = hist.Hist(ax, axf, storage=hist.storage.Weight())
    h.view()["value"] = vals
    h.view()["variance"] = np.abs(vals)
    tw.add_process(h, "sig", "ch0", signal=True, fold_axis="mcfold")
    hz = h.copy()
    hz.view()["variance"] = 0.0
    tw.add_process(hz, "nostat", "ch0", fold_axis="mcfold")
    hv = h.copy()
    tw.add_process(
        hv,
        "scaled",
        "ch0",
        fold_axis="mcfold",
        variances=_hist1d(ax, np.full(nb, 6.0)),
    )
    fn = _write(tw, tmp_path, f"clip_{int(sparse)}.hdf5")
    ind = inputdata.FitInputData(fn, None)
    if sparse:
        full = np.zeros((nb, 3))
        idx = np.asarray(ind.norm.indices)
        full[idx[:, 0], idx[:, 1]] = np.asarray(ind.norm.values)
        F = np.zeros((k, nb, 3))
        V = np.zeros((k, nb, 3))
        for i in range(k):
            F[i][idx[:, 0], idx[:, 1]] = np.asarray(ind.norm_folds)[i]
            V[i][idx[:, 0], idx[:, 1]] = np.asarray(ind.sumw2_folds)[i]
    else:
        full = np.asarray(ind.norm)[:nb]
        F = np.asarray(ind.norm_folds)[:, :nb]
        V = np.asarray(ind.sumw2_folds)[:, :nb]
    np.testing.assert_allclose(F.sum(0), full, atol=1e-12)
    assert np.all(F >= 0.0)
    sig = 0
    np.testing.assert_allclose(full[:, sig], [9, 2, 0, 4, 0, 4])
    for b in (1, 2):  # a negative fold: no fold structure, no split variance
        np.testing.assert_allclose(F[:, b, sig], full[b, sig] / k)
        np.testing.assert_array_equal(V[:, b, sig], 0.0)
    np.testing.assert_allclose(F[:, 0, sig], [5.0, 4.0])
    np.testing.assert_allclose(V[:, 0, sig], [5.0, 4.0])
    nostat = 1
    np.testing.assert_allclose(F[:, :, nostat], np.tile(full[:, nostat] / k, (k, 1)))
    np.testing.assert_array_equal(V[:, :, nostat], 0.0)
    scaled = 2
    np.testing.assert_allclose(V[:, 0, scaled], 6.0 * np.array([5.0, 4.0]) / 9.0)


@pytest.mark.parametrize("method", ["kfold", "continuousM"])
def test_gauss_newton_includes_the_expected_marginal_variance_term(method, tmp_path):
    """Where the bin-by-bin stat variance V(x) moves with the parameters, the
    Gauss-Newton form of a marginal bin-by-bin stat term (profile + 1/2 log V:
    the fold methods' meat, the continuous-M objective) adds the expectation of
    what it drops, -1/2 sum_b dV dV^T / V^2 (E[r^2] = V, E[r J] = -dV / 2). For
    chisq, normal-multiplicative full mode and unit weights: J_bp = sumw_bp,
    V_b = y_b + sum_p sumw_bp x_p^2, dV_bp = 2 sumw_bp x_p."""
    full = ["--binByBinStatType", "normal-multiplicative", "--binByBinStatMode", "full"]
    args = ["--chisqFit", "--allowNegativeParam", "--covMode", "fisher", *full]
    if method == "kfold":
        fn, arr = make_small_fold_toy(tmp_path, 2)
        sumw = np.stack([fp.sum(0) for fp in arr["folds"]])
    else:
        fn, arr = make_mcstat_moment_toy(tmp_path, bbb_variance=True)
        sumw = arr["sumw"]
    f = fit_toy(fn, tmp_path, *args, "--mcStatDebias", method)
    y = arr["data"]
    x = f.x.numpy()[:2]
    V = y + (x**2) @ sumw
    dV = 2.0 * sumw * x[:, None]
    ref = np.einsum("ib,jb->ij", sumw / V, sumw) - 0.5 * np.einsum(
        "ib,jb->ij", dV / V**2, dV
    )
    _, _, h = f.loss_val_grad_hess()
    if method == "kfold":
        got = np.asarray(f.fisher_curvature_full(f.hess_meat()))[:2, :2]
    else:
        got = np.asarray(f.fisher_curvature(h))[:2, :2]
        ref = ref - arr["M"]
    np.testing.assert_allclose(got, ref, rtol=1e-8)


# ---------------------------------------------------------------------------
# empty replicas, unbalanced splits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("poisson", [False, True], ids=["chisq", "poisson"])
def test_empty_replica_keeps_the_gradient_finite(poisson, k, tmp_path):
    """A process with MC events in a bin can have all of them in one fold, so the
    separately profiled replica without that fold sees a zero template that is
    not masked (the masks come from the full sample). The gamma full-mode
    profile divides kstat by the template for its threshold; that must not turn
    the gradient NaN (WMass rabbit#141 review). Bin 2: the background's folds are
    [4, 0, ...]. For chisq also a bin where the replica is empty for every
    process."""
    nb = 6
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    sig = np.tile(np.array([200, 150, 100, 75, 50, 40], float), (k, 1))
    bkg = np.tile(np.array([30, 20, 4, 15, 10, 5], float), (k, 1))
    bkg[1:, 2] = 0.0
    if not poisson:
        sig[1:, 4] = 0.0  # bin 4: all the events of every process in fold 0
        bkg[1:, 4] = 0.0
    tw = TensorWriter(sparse=False)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, sig.sum(0) + bkg.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, sig), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_process(_fold_hist(ax, bkg), "bkg", "ch0", fold_axis="mcfold")
    tw.add_norm_systematic("bkg_norm", "bkg", "ch0", 1.1)
    fn = _write(tw, tmp_path, f"empty_replica_{int(poisson)}.hdf5")
    for bbb in (
        ["--binByBinStatType", "gamma", "--binByBinStatMode", "full"],
        ["--binByBinStatType", "gamma"],
        ["--binByBinStatType", "normal-multiplicative", "--binByBinStatMode", "full"],
    ):
        args = ["--mcStatDebias", "kfold", *bbb] + ([] if poisson else ["--chisqFit"])
        options = (
            _driver()
            .make_parser()
            .parse_args([str(fn), "-o", str(tmp_path), "-t", "0", *args])
        )
        indata = inputdata.FitInputData(str(fn), None)
        pm = ph.load_models([["Mu"]], indata, **vars(options))
        f = fitter.Fitter(indata, pm, options, do_blinding=False)
        f.defaultassign()
        f.set_nobs(indata.data_obs)
        val, grad = f.loss_val_grad()
        assert np.isfinite(float(val)), bbb
        assert np.all(np.isfinite(np.asarray(grad))), bbb


@pytest.mark.parametrize("k", [2, 4])
def test_poisson_fold_fit_refuses_data_in_an_empty_replica(k, tmp_path):
    """A bin whose events are all in one fold, for every process, is empty in the
    replica without that fold, at any parameter values: a Poisson fold fit cannot
    accommodate data there and refuses it explicitly (the folds depend only on
    the simulation). No data in the bin, or a chisq fit, is fine; so are events
    in two folds, for k > 2."""
    nb = 4
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    sig = np.tile(np.array([100, 80, 5, 40], float), (k, 1))
    bkg = np.tile(np.array([20, 10, 3, 5], float), (k, 1))
    sig[1:, 2] = bkg[1:, 2] = 0.0
    if k > 2:
        sig[2:, 3] = bkg[2:, 3] = 0.0  # events in folds 0 and 1: no empty replica
    tw = TensorWriter(sparse=False)
    tw.add_channel([ax], "ch0")
    data = sig.sum(0) + bkg.sum(0)
    tw.add_data(_hist1d(ax, data), "ch0")
    tw.add_process(_fold_hist(ax, sig), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_process(_fold_hist(ax, bkg), "bkg", "ch0", fold_axis="mcfold")
    fn = _write(tw, tmp_path, "empty_replica_data.hdf5")

    def make(*extra):
        options = (
            _driver()
            .make_parser()
            .parse_args(
                [
                    str(fn),
                    "-o",
                    str(tmp_path),
                    "-t",
                    "0",
                    "--mcStatDebias",
                    "kfold",
                    *extra,
                ]
            )
        )
        indata = inputdata.FitInputData(str(fn), None)
        pm = ph.load_models([["Mu"]], indata, **vars(options))
        f = fitter.Fitter(indata, pm, options, do_blinding=False)
        f.defaultassign()
        return f, indata

    f, indata = make()
    with pytest.raises(RuntimeError, match="all their MC events in one fold"):
        f.set_nobs(indata.data_obs)
    empty = data.copy()
    empty[2] = 0.0
    f.set_nobs(tf.constant(empty))  # no data in that bin: fine
    f, indata = make("--chisqFit")
    f.set_nobs(indata.data_obs)  # chisq: the replica's term stays finite


@pytest.mark.parametrize(
    "bbb",
    [
        ["--binByBinStatType", "gamma", "--binByBinStatMode", "full"],
        ["--binByBinStatType", "gamma"],
    ],
    ids=["gamma-full", "gamma-lite"],
)
def test_split_meat_stays_finite_for_unbalanced_folds(bbb, tmp_path):
    """The split meat is evaluated at the realized split, here with strongly
    unbalanced folds ([5, 1, 0] events) in one bin of the background, and at the
    mean split, whose replicas are the full prediction: finite for any k."""
    nb, k = 4, 3
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    sig = np.array([[50, 40, 30, 20], [50, 40, 30, 20], [50, 40, 30, 20]], float)
    bkg = np.array([[10, 8, 5, 4], [10, 8, 1, 4], [10, 8, 0, 4]], float)
    tw = TensorWriter(sparse=False)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, sig.sum(0) + bkg.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, sig), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_process(_fold_hist(ax, bkg), "bkg", "ch0", fold_axis="mcfold")
    tw.add_norm_systematic("bkg_norm", "bkg", "ch0", 1.1)
    fn = _write(tw, tmp_path, "unbalanced.hdf5")
    f = fit_toy(fn, tmp_path, "--mcStatDebias", "kfold", *bbb)
    B = np.asarray(f.mcstat_split_meat())
    assert np.all(np.isfinite(B))
    S = np.asarray(f.mcstat_postfit_covariances(*f.loss_val_grad_hess()[1:])[3])
    assert np.all(np.isfinite(S))


def _partial_fold_toy(tmp_path, sparse):
    ax = hist.axis.Integer(0, 3, name="x", flow=False)
    tw = TensorWriter(sparse=sparse)
    tw.add_channel([ax], "ch0")
    folds = np.array([[12, 2, 0], [14, 3, 0], [16, 4, 0]], float)
    background = np.full(3, 50.0)
    y = folds.sum(0) + background
    tw.add_data(_hist1d(ax, y))
    tw.add_process(_fold_hist(ax, folds), "sig", signal=True, fold_axis="mcfold")
    tw.add_process(_hist1d(ax, background), "bkg")
    fn = _write(tw, tmp_path, "partial.hdf5")
    return fn, folds, background, y


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("mode", ["lite", "full", "dynamic"])
def test_compensator_uses_split_share_of_each_beta(sparse, mode, tmp_path):
    """V includes both processes. S has just one signal bin after opt-out."""
    fn, folds, background, y = _partial_fold_toy(tmp_path, sparse)
    opts = (
        ["--binByBinStatDynamic"] if mode == "dynamic" else ["--binByBinStatMode", mode]
    )
    f = _fold_fitter(
        fn,
        tmp_path,
        "--chisqFit",
        "--allowNegativeParam",
        "--mcStatFoldMinKstat",
        "30",
        "--binByBinStatType",
        "normal-multiplicative",
        *opts,
    )
    f.set_nobs(tf.constant(y), variances=tf.constant(y))
    assert f.mcstat_bb_compensator_value() == pytest.approx(0.0, abs=1e-14)
    _set_param(f, "sig", 1.5)
    s, b = folds[:, 0].sum(), background[0]
    if mode == "lite":
        # One beta scales the whole bin.
        scale2 = ((1.5 * s + b) / (s + b)) ** 2
        split, total = s * scale2, (s + b) * scale2
    else:
        split, total = s * 1.5**2, s * 1.5**2 + b
    expected = 0.5 * (split / (y[0] + total) - s / (y[0] + s + b))
    assert f.mcstat_bb_compensator_value() == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("sparse", [False, True])
def test_gof_only_subtracts_folded_variance(sparse, tmp_path):
    """Only the signal is split, and its second bin opts out at kstat < 30."""
    fn, folds, background, y = _partial_fold_toy(tmp_path, sparse)
    f = _fold_fitter(fn, tmp_path, *LINEAR_CHISQ, "--mcStatFoldMinKstat", "30")
    _set_param(f, "sig", 1.5)
    rho = (1.5**2 * folds.sum(0) + background) / y
    split = 1.5**2 * folds[:, 0].sum() / y[0]
    g = f.mcstat_gof(1.0, trace_AinvH=1.0)
    assert g["g_mean"] == pytest.approx(-split)
    assert g["g_sigma"] == pytest.approx(split)  # sqrt(2 / (k - 1)) = 1
    assert g["mean"] == pytest.approx(np.sum(1 + rho) - 1 - split)


@pytest.mark.parametrize("sparse", [False, True])
def test_low_neff_mask_applies_to_all_replicas(sparse, tmp_path):
    ax = hist.axis.Integer(0, 2, name="x", flow=False)
    tw = TensorWriter(sparse=sparse, zero_syst_low_neff=30)
    tw.add_channel([ax], "ch0")
    folds = np.array([[4, 40], [5, 50], [6, 60]], float)
    tw.add_data(_hist1d(ax, folds.sum(0)))
    tw.add_process(_fold_hist(ax, folds), "sig", signal=True, fold_axis="mcfold")
    up = folds * np.array([1.1, 1.2, 1.3])[:, None]
    tw.add_systematic(
        [_fold_hist(ax, up), _fold_hist(ax, 0.9 * folds)],
        "shape",
        "sig",
        "ch0",
        symmetrize="average" if sparse else None,
        fold_axis="mcfold",
    )
    fn = _write(tw, tmp_path, "neff.hdf5")
    f = _fold_fitter(fn, tmp_path)
    nominal = np.asarray(f._compute_replica_yields())
    for value in (1.0, -1.0):
        _set_param(f, "shape", value)
        pred = np.asarray(f._compute_replica_yields())
        np.testing.assert_allclose(pred[:, 0], nominal[:, 0])
        assert np.all(np.abs(pred[:, 1] - nominal[:, 1]) > 1.0)


@pytest.mark.parametrize("sparse", [False, True])
def test_invalid_fold_metadata_rejected(tmp_path, sparse):
    import h5py

    fn = make_folded_syst_toy(tmp_path, k=4, sparse=sparse, nbins=6)
    with h5py.File(fn, "r+") as h5:
        del h5.attrs["mcstat_fold_variation_policy"]
        h5.attrs["mcstat_fold_logk"] = np.bytes_("leave_one_out")
    with pytest.warns(RuntimeWarning, match="Legacy split"):
        inputdata.FitInputData(fn, None)
    with h5py.File(fn, "r+") as h5:
        h5.attrs["mcstat_fold_k"] = 2
        del h5.attrs["mcstat_fold_logk"]
    with pytest.raises(RuntimeError, match="mcstat_fold_k"):
        inputdata.FitInputData(fn, None)


@pytest.mark.parametrize("k", [2, 3, 8, 9, 32])
def test_leave_one_out_dominant_fold(k):
    """Total minus a single large fold can spuriously empty a replica."""
    from rabbit.common import leave_one_out_sums

    folds = np.arange(1, 2 * k + 1, dtype=float).reshape(k, 2)
    folds[k // 2, 0] = 1.0e24
    expected = np.stack(
        [np.delete(folds, i, axis=0).sum(0) for i in reversed(range(k))]
    )
    np.testing.assert_allclose(leave_one_out_sums(folds), expected)
    result = fitter.Fitter._leave_one_out_templates(tf.constant(folds))
    np.testing.assert_allclose(result, k / (k - 1) * expected, rtol=1e-13)


def test_fold_axis_flow_and_zero_variance():
    ax = hist.axis.Integer(0, 2, name="x")
    fold = hist.axis.Integer(0, 3, name="fold")
    tw = TensorWriter()
    tw.add_channel([ax], "ch0", masked=True, flow=True)
    h = hist.Hist(fold, ax, storage=hist.storage.Weight())
    h.view(flow=True)["value"][1:-1] = np.arange(1, 13).reshape(3, 4)
    h.view(flow=True)["variance"] = h.values(flow=True)
    h.view()["variance"][:, 0] = 0
    tw.add_process(h, "sig", fold_axis="fold")
    stored = tw.dict_norm_folds["ch0"]["sig"]
    np.testing.assert_allclose(stored[:, 1], 6)
    np.testing.assert_allclose(
        stored[:, [0, 2, 3]], h.values(flow=True)[1:-1, [0, 2, 3]]
    )
    h.view(flow=True)["value"][-1, 1] = 1
    with pytest.raises(ValueError, match="flow bin"):
        tw.add_systematic(h, "shape", "sig", "ch0", fold_axis="fold")


@pytest.mark.parametrize("systematic_type", ["normal", "log_normal"])
def test_low_stat_replica_shares_variation_across_the_bin(tmp_path, systematic_type):
    # Only the replica omitting the first fold has fewer than 3 events.
    folds = np.array([[2.0], [1.0], [1.0], [0.0]])
    up = folds.copy()
    up[0] += 0.4
    ax = hist.axis.Integer(0, 1, name="x", flow=False)
    tw = TensorWriter(systematic_type=systematic_type)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, folds.sum(0)))
    tw.add_process(_fold_hist(ax, folds), "sig", signal=True, fold_axis="mcfold")
    tw.add_systematic(_fold_hist(ax, up), "s", "sig", "ch0", fold_axis="mcfold")
    f = _fold_fitter(_write(tw, tmp_path, "few.hdf5"), tmp_path)
    _set_param(f, "s", 1.0)
    pred = np.asarray(f._compute_replica_yields())
    np.testing.assert_allclose(pred, 1.1 * replicas(folds))
    np.testing.assert_allclose(pred.mean(0), up.sum(0))


@pytest.mark.parametrize("sparse", [False, True])
def test_fisher_uses_full_jacobian_for_split_logk(sparse, tmp_path):
    """At equal nominal folds the Asimov residuals vanish in every term,
    so the observed Hessian and the Fisher bread must agree. The full
    log of the mean is different from the mean of the replica logs."""
    ax = hist.axis.Integer(0, 1, name="x", flow=False)
    folds = np.full((4, 1), 25.0)
    up = np.array([[27.0], [30.0], [44.0], [55.0]])
    tw = TensorWriter(sparse=sparse)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, folds.sum(0)))
    tw.add_process(_fold_hist(ax, folds), "sig", signal=True, fold_axis="mcfold")
    tw.add_systematic(_fold_hist(ax, up), "s", "sig", "ch0", fold_axis="mcfold")
    f = _fold_fitter(_write(tw, tmp_path, "split.hdf5"), tmp_path, *LINEAR_CHISQ)
    observed = f.loss_val_grad_hess()[2]
    expected = 1 + 100 * (
        4 * np.log(up.sum() / 100) ** 2 - 0.75 * np.sum(np.log(replicas(up) / 100) ** 2)
    )
    assert np.asarray(observed)[1, 1] == pytest.approx(expected)
    np.testing.assert_allclose(f.fisher_curvature(observed), observed, atol=1e-10)


@pytest.mark.parametrize(
    "bbb",
    [
        ["--binByBinStatType", "gamma"],
        ["--binByBinStatType", "normal-multiplicative"],
        ["--binByBinStatType", "normal-multiplicative", "--binByBinStatMode", "full"],
    ],
)
def test_nothing_split_is_the_ordinary_fit(bbb, tmp_path):
    nb, k = 50, 4
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    sig, bkg = np.linspace(400.0, 800.0, nb), np.full(nb, 1000.0)
    tw = TensorWriter()
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, 1.02 * sig + 0.97 * bkg), "ch0")
    h = _fold_hist(ax, np.tile(sig / k, (k, 1)))
    h.view()["variance"] = 0.0
    tw.add_process(h, "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_process(_hist1d(ax, bkg), "bkg", "ch0", signal=True)
    fn = _write(tw, tmp_path, "nothing_split.hdf5")
    args = ["--chisqFit", "--allowNegativeParam", *bbb]
    plain = fit_toy(fn, tmp_path, *args)
    kfold = fit_toy(fn, tmp_path, *args, "--mcStatDebias", "kfold")
    np.testing.assert_allclose(kfold.x.numpy(), plain.x.numpy(), atol=1e-6)


@pytest.mark.parametrize(
    "folds, up",
    [
        ([40, 0, 0, 0], [40, 1, 2, 2]),
        ([40, 10], [40, 0]),
        ([40, 10, 5], [40, -10, 5]),
    ],
)
@pytest.mark.parametrize("as_difference", [True, False])
def test_undefined_log_ratio_shares_full_slope(folds, up, as_difference, tmp_path):
    """If a replica cannot represent the variation, share the multiplicative
    response for the entire bin, including the nonempty replicas."""
    nominal, varied = (np.array(a, float)[:, None] for a in (folds, up))
    ax = hist.axis.Integer(0, 1, name="x", flow=False)
    tw = TensorWriter()
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, nominal.sum(0)))
    tw.add_process(_fold_hist(ax, nominal), "sig", signal=True, fold_axis="mcfold")
    variation = varied - nominal if as_difference else varied
    h = _fold_hist(ax, variation)
    h.view()["variance"] = np.abs(variation.T)
    tw.add_systematic(
        h, "s", "sig", "ch0", fold_axis="mcfold", as_difference=as_difference
    )
    _, _, full, split = _read_logk(_write(tw, tmp_path, "migration.hdf5"))
    np.testing.assert_allclose(full, np.log(sum(up) / sum(folds)))
    np.testing.assert_allclose(split, np.broadcast_to(full, split.shape))


@pytest.mark.parametrize("nmasked", [1, 9])
@pytest.mark.parametrize("kind", ["normal", "log_normal"])
def test_masked_split_contraction(nmasked, kind, tmp_path):
    """Both layouts must give the same predictions and gradients for active bins."""
    tw = TensorWriter(systematic_type=kind)
    for name, n in [("active", 3), ("masked", nmasked)]:
        ax = hist.axis.Integer(0, n, name="x", flow=False)
        tw.add_channel([ax], name, masked=name == "masked")
        folds = np.arange(4 * n, dtype=float).reshape(4, n) + 10
        if name == "active":
            tw.add_data(_hist1d(ax, folds.sum(0)), name)
        tw.add_process(
            _fold_hist(ax, folds), "sig", name, signal=True, fold_axis="mcfold"
        )
        up = folds + np.arange(4)[:, None]
        tw.add_systematic(_fold_hist(ax, up), "s", "sig", name, fold_axis="mcfold")
    f = _fold_fitter(_write(tw, tmp_path, "masked.hdf5"), tmp_path)
    _set_param(f, "s", 0.35)
    with tf.GradientTape(persistent=True) as tape:
        all_bins = f._compute_replica_yields(full=True)
        active = f._compute_replica_yields()
        ref = tf.reduce_sum(all_bins[:, :3])
        obs = tf.reduce_sum(active)
    assert all_bins.shape == (4, 3 + nmasked)
    np.testing.assert_allclose(active, all_bins[:, :3], rtol=1e-12)
    np.testing.assert_allclose(
        tape.gradient(obs, f.x), tape.gradient(ref, f.x), rtol=1e-12
    )
