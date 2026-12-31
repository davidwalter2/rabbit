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
    _fold_hist,
    _hist1d,
    _write,
    degenerate_toy_arrays,
    fit_toy,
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


def make_folded_syst_toy(
    path,
    k=2,
    sparse=False,
    split=True,
    systematic_type="log_normal",
    nbins=50,
    nominal_range=(800.0, 1200.0),
    seed=7,
):
    """One folded signal process 'sig' (k folds) with a 'tilt' systematic whose
    up-variation reweights each fold's OWN events, so its logk carries fold-
    specific MC noise.

    split=True adds the systematic with fold_axis (split logk per fold);
    split=False adds the summed up template without folds (shared logk).
    Asimov data = the smooth nominal. Returns the filename.
    """
    rng = np.random.default_rng(seed)
    nom = np.linspace(*nominal_range, nbins)
    folds = split_into_folds(rng, rng.poisson(nom), k)
    w = 1.0 + 0.15 * (np.linspace(0.0, 1.0, nbins) - 0.5)
    upfolds = np.stack([rng.poisson(np.maximum(folds[i] * w, 0.0)) for i in range(k)])
    ax = hist.axis.Regular(nbins, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=sparse, systematic_type=systematic_type)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, nom), "ch0")
    tw.add_process(_fold_hist(ax, folds), "sig", "ch0", signal=True, fold_axis="mcfold")
    if split:
        tw.add_systematic(
            _fold_hist(ax, upfolds), "tilt", "sig", "ch0", fold_axis="mcfold"
        )
    else:
        tw.add_systematic(_hist1d(ax, upfolds.sum(0)), "tilt", "sig", "ch0")
    name = (
        f"toy_{'split' if split else 'shared'}logk_k{k}_nb{nbins}_s{seed}_"
        f"{'sp' if sparse else 'de'}_{systematic_type}.hdf5"
    )
    return _write(tw, path, name)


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


def leave_one_out(folds):
    """[k, ...] sums over all the folds but one, of fold templates [k, ...]:
    sample r lacks fold k - 1 - r (the order rabbit writes and reads)."""
    folds = np.asarray(folds, dtype=float)
    return folds.sum(0)[None] - folds[::-1]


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
    [("log_normal", False), ("log_normal", True), ("normal", False)],
    ids=["log_normal", "log_normal-sparse", "normal"],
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
@pytest.mark.parametrize("k", [2, 3, 5, 8])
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
    replicas stay the full prediction at any value of the nuisance. So does a
    single sample with too few effective MC events (here cancelling weights),
    whose own variation would be the ratio of two noise-dominated sums. An empty
    sample has no variation, as an empty full template. Everywhere else the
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
    # the sample with too few effective events: the full logk
    ref[-1, low] = logk[low, ineg, isyst]
    # an empty sample has no variation
    ref[-1, empty] = 0.0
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


# ---------------------------------------------------------------------------
# bounded fold deviations (--mcStatFoldBound)
# ---------------------------------------------------------------------------


def _fold_fitter(fn, tmp_path, *extra):
    """The Fitter `rabbit_fit.py fn -t 0 --mcStatDebias kfold *extra` builds, at
    its default point with the data set (not minimized)."""
    options = (
        _driver()
        .make_parser()
        .parse_args(
            [str(fn), "-o", str(tmp_path), "-t", "0", "--mcStatDebias", "kfold"]
            + list(extra)
        )
    )
    indata = inputdata.FitInputData(str(fn), None)
    pm = ph.load_models([["Mu"]], indata, **vars(options))
    f = fitter.Fitter(indata, pm, options, do_blinding=False)
    f.defaultassign()
    f.set_nobs(indata.data_obs)
    return f


def _set_param(f, name, value):
    names = [p.decode() if isinstance(p, bytes) else str(p) for p in f.parms]
    x = f.x.numpy()
    x[names.index(name)] = value
    f.x.assign(x)


def make_one_fold_variation_toy(path, k=2, sparse=False):
    """A process 'sig' of ~100 unit-weight MC events per bin and fold, with a
    folded systematic 'onefold' that varies fold 0 only (+50%), as a variation
    carried by a few events of one fold would: its fold logk differ by log 1.5
    in every bin. Asimov data = the nominal. Returns the filename."""
    nb = 5
    folds = np.random.default_rng(3).poisson(100.0, size=(k, nb)).astype(float)
    up = folds.copy()
    up[0] *= 1.5
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=sparse)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, folds), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_systematic(_fold_hist(ax, up), "onefold", "sig", "ch0", fold_axis="mcfold")
    return _write(tw, path, f"onefold_k{k}_{'sp' if sparse else 'de'}.hdf5")


def test_bound_of_the_replica_deviations(tmp_path):
    """The bounded deviations of k = 2, d = x / (1 + x^2 / kappa^2) of each half's
    own x, and of k > 2: one common factor 1 / (1 + s^2 / kappa^2) for the
    replicas of a template, s^2 = (k-1)/k sum_r x_r^2, so that deviations that
    add up to zero still do. Their size s is at most kappa / 2 (taper) or kappa
    (tanh)."""
    kappa = 0.5
    rng = np.random.default_rng(2)
    for form in FORMS:
        for k in (2, 4):
            f = _fold_fitter(
                make_one_fold_variation_toy(tmp_path, k=k),
                tmp_path,
                *BOUND,
                "--mcStatFoldBoundForm",
                form,
                *NO_SHARING,
            )
            x = rng.normal(size=(k, 3, 40)) * np.logspace(-3, 2, 40)
            x -= x.mean(0)
            s = np.abs(x) if k == 2 else np.sqrt((k - 1) / k * np.sum(x**2, 0))[None]
            if form == "taper":
                ref = x / (1 + (s / kappa) ** 2)
            else:
                ref = x * kappa / s * np.tanh(s / kappa)
            d = np.asarray(f._bound_fold_deviation(tf.constant(x)))
            np.testing.assert_allclose(d, ref, rtol=1e-12)
            np.testing.assert_allclose(d.sum(0), 0.0, atol=1e-12)
            size = np.sqrt((k - 1) / k * np.sum(d**2, 0))
            assert size.max() <= (0.5 if form == "taper" else 1.0) * kappa * (1 + 1e-9)
            # slope 1 at zero
            assert np.abs(d[..., 0] / x[..., 0] - 1).max() < 1e-3


FORMS = ["taper", "tanh"]
# the bound alone, without the shared-logk fallback for noisy templates (the
# one-fold toy's fold deviation norm, ~0.2, is above the threshold of 0.1)
NO_SHARING = ("--mcStatFoldMaxDeviation", "0")
# the protections are off by default
BOUND = ("--mcStatFoldBound", "0.5")


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_fold_bound_leaves_the_nominal_point_unchanged(sparse, form, k, tmp_path):
    """Both bounds have value 0, slope 1 and curvature 0 at x = 0: the de-biased
    loss, gradient and Hessian at the nominal point (where every deviation x
    vanishes) are those of the unbounded objective, i.e. the noise-floor
    subtraction is untouched."""
    fn = make_folded_syst_toy(tmp_path, k=k, sparse=sparse, split=True)
    bound = ("--mcStatFoldBound", "0.5", "--mcStatFoldBoundForm", form)
    got = _fold_fitter(fn, tmp_path, *bound).loss_val_grad_hess()
    ref = _fold_fitter(fn, tmp_path, "--mcStatFoldBound", "0").loss_val_grad_hess()
    for g, r in zip(got, ref):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-12, atol=1e-9)


def _fold_log_ratios(f):
    """log of (replica prediction / replica nominal) over (full prediction / full
    nominal) per (replica, bin, process): the bounded deviation d of each
    replica."""
    _, norm_full = f._compute_yields_noBBB(full=False, compute_norm=True)
    _, norm_r = f._compute_replica_yields(return_norm=True)
    nominal_r = np.asarray(f.norm_replicas)[:, : f.indata.nbins]
    nominal = np.asarray(f.indata.norm)[: f.indata.nbins]
    ratio = (np.asarray(norm_r) / nominal_r) / (np.asarray(norm_full) / nominal)[None]
    return np.log(ratio)


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize(
    "form, bound, dmax",
    [("taper", 0.5, 0.25), ("tanh", 0.5, 0.5), ("taper", 0.0, None)],
    ids=["taper", "tanh", "unbounded"],
)
def test_fold_bound_keeps_each_replica_near_the_full_template(
    form, bound, dmax, k, tmp_path
):
    """Far along the systematic the deviations of the replicas from the
    full-sample variation have a size of at most dmax (kappa/2 for the taper,
    kappa for tanh; for k = 2 the size of each half's own deviation); unbounded,
    the replicas that have fold 0 run ahead by e^x."""
    fn = make_one_fold_variation_toy(tmp_path, k=k)
    args = ("--mcStatFoldBound", str(bound), "--mcStatFoldBoundForm", form)
    f = _fold_fitter(fn, tmp_path, *args, *NO_SHARING)
    _set_param(f, "onefold", 30.0)
    d = _fold_log_ratios(f)
    size = np.abs(d) if k == 2 else np.sqrt((k - 1) / k * np.sum(d**2, axis=0))
    if dmax is None:
        assert size.max() > 1.0
    else:
        assert 0.1 * dmax < size.max() <= dmax * (1 + 1e-9)


@pytest.mark.parametrize("k", [2, 4])
def test_fold_taper_hands_the_replica_back_to_the_full_template(k, tmp_path):
    """The taper returns to the shared logk for |x| >> kappa: very far along the
    systematic the replicas follow the full-sample variation, d ~ kappa^2 / x, so
    the objective there is that of a shared systematic, with no gain for the
    fit."""
    f = _fold_fitter(
        make_one_fold_variation_toy(tmp_path, k=k), tmp_path, *BOUND, *NO_SHARING
    )
    # size of x ~ 400 kappa for k = 2, ~ 200 kappa for k = 4, in every bin
    _set_param(f, "onefold", 1000.0)
    assert np.abs(_fold_log_ratios(f)).max() < 0.01 * 0.5


@pytest.mark.parametrize("k, far", [(2, 30.0), (4, 60.0)])
@pytest.mark.parametrize("form", FORMS)
def test_fold_bound_keeps_the_objective_bounded(form, k, far, tmp_path):
    """The one-fold variation drives the unbounded jackknife objective to -inf
    along the systematic (the replicas that have the fold outgrow the full
    template: turnover at theta ~ 8 for two folds, later for more); bounded it
    rises like an ordinary likelihood."""
    fn = make_one_fold_variation_toy(tmp_path, k=k)
    for bound in (0.5, 0.0):
        f = _fold_fitter(
            fn,
            tmp_path,
            "--mcStatFoldBound",
            str(bound),
            "--mcStatFoldBoundForm",
            form,
            "--noBinByBinStat",
            *NO_SHARING,
        )
        losses = []
        for theta in (0.0, 10.0, far):
            _set_param(f, "onefold", theta)
            losses.append(float(f.loss_val_grad()[0]))
        if bound > 0:
            assert losses[0] < losses[1] < losses[2], losses
        else:
            assert losses[2] < losses[0] - 1e6, losses


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("form", FORMS)
def test_fold_bound_dense_equals_sparse(form, k, tmp_path):
    """The bound acts on the dense split logk and on the sparse delta alike: the
    same replica predictions where it is active."""
    preds = []
    for sparse in (False, True):
        fn = make_one_fold_variation_toy(tmp_path, k=k, sparse=sparse)
        f = _fold_fitter(
            fn, tmp_path, *BOUND, "--mcStatFoldBoundForm", form, *NO_SHARING
        )
        _set_param(f, "onefold", 30.0)
        preds.append(np.asarray(f._compute_replica_yields()))
    np.testing.assert_allclose(preds[1], preds[0], rtol=1e-10)


def make_mixed_noise_toy(path, sparse=False):
    """'sig' (~1000 unit-weight MC events per bin and fold) with a folded 'tilt'
    whose fold variations differ by their MC noise only (fold deviation norm
    ~0.03), and 'bkg' (~100 per bin and fold) with a folded 'onefold' varying
    fold 0 only (+50%, fold deviation norm ~0.2). Asimov data. Returns the
    filename."""
    nb, k = 5, 2
    rng = np.random.default_rng(5)
    sig = rng.poisson(1000.0, size=(k, nb)).astype(float)
    w = 1.0 + 0.1 * (np.linspace(0.0, 1.0, nb) - 0.5)
    sig_up = np.stack([rng.poisson(sig[i] * w) for i in range(k)]).astype(float)
    bkg = rng.poisson(100.0, size=(k, nb)).astype(float)
    bkg_up = bkg.copy()
    bkg_up[0] *= 1.5
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=sparse)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, sig.sum(0) + bkg.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, sig), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_process(_fold_hist(ax, bkg), "bkg", "ch0", fold_axis="mcfold")
    tw.add_systematic(_fold_hist(ax, sig_up), "tilt", "sig", "ch0", fold_axis="mcfold")
    tw.add_systematic(
        _fold_hist(ax, bkg_up), "onefold", "bkg", "ch0", fold_axis="mcfold"
    )
    return _write(tw, path, f"mixed_noise_{'sp' if sparse else 'de'}.hdf5")


def test_noisy_fold_templates_take_the_shared_logk(tmp_path):
    """Templates whose fold deviation norm exceeds --mcStatFoldMaxDeviation follow
    the full-sample variation in every fold (shared logk); the others keep their
    own fold variations."""
    fn = make_mixed_noise_toy(tmp_path)
    for tau, bkg_shared in (("0.1", True), ("0", False)):
        f = _fold_fitter(fn, tmp_path, "--mcStatFoldMaxDeviation", tau)
        procs = [p.decode() if isinstance(p, bytes) else str(p) for p in f.indata.procs]
        isig, ibkg = procs.index("sig"), procs.index("bkg")
        _set_param(f, "onefold", 30.0)
        _set_param(f, "tilt", 3.0)
        d = _fold_log_ratios(f)
        assert np.abs(d[:, :, isig]).max() > 1e-3  # split logk kept
        if bkg_shared:
            flags = f.mcstat_fold_shared_templates[: f.indata.nbins]
            assert flags[:, ibkg].all() and not flags[:, isig].any()
            np.testing.assert_allclose(d[:, :, ibkg], 0.0, atol=1e-12)
        else:
            assert f.mcstat_fold_shared_templates is None
            assert np.abs(d[:, :, ibkg]).max() > 1e-3


def test_fold_templates_below_the_threshold_are_untouched(tmp_path):
    """No template of a well-measured systematic crosses the threshold: the
    de-biased loss, gradient and Hessian away from the nominal point are those
    without --mcStatFoldMaxDeviation."""
    fn = make_folded_syst_toy(tmp_path, k=2, split=True)
    res = []
    for tau in ("0.1", "0"):
        f = _fold_fitter(fn, tmp_path, "--mcStatFoldMaxDeviation", tau)
        if tau != "0":
            assert not f.mcstat_fold_shared_templates.any()
        _set_param(f, "tilt", 1.5)
        res.append(f.loss_val_grad_hess())
    for g, r in zip(*res):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-12, atol=1e-9)


def test_noisy_fold_templates_dense_equals_sparse(tmp_path):
    """The shared logk is given in dense (split logk) and sparse (delta) storage
    alike: the same replica predictions."""
    preds = []
    for sparse in (False, True):
        f = _fold_fitter(
            make_mixed_noise_toy(tmp_path, sparse=sparse),
            tmp_path,
            *BOUND,
            "--mcStatFoldMaxDeviation",
            "0.1",
        )
        _set_param(f, "onefold", 30.0)
        _set_param(f, "tilt", 3.0)
        preds.append(np.asarray(f._compute_replica_yields()))
    np.testing.assert_allclose(preds[1], preds[0], rtol=1e-10)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("k", [2, 3, 8])
def test_fold_deviation_norm_measures_the_full_template_for_any_k(k, sparse, tmp_path):
    """The fold deviation norm is sqrt(k-1) times the largest over the replicas of
    |logk_r - logk| (L2 over the systematics). The factor makes it an estimate of
    the MC-stat uncertainty of the full-sample logk for any number of folds: for
    folds of equal nominal N / k whose relative variations differ from their mean
    by delta_f it is max_f |delta_f| / sqrt(k-1) to first order, and delta_f has
    k - 1 times the variance of the full variation. A threshold just below it
    flags the template, one just above does not."""
    rng = np.random.default_rng(23)
    folds = np.full((k, 1), 4000.0 / k)
    ups = [folds * (1.02 + rng.normal(0.0, 0.01 * np.sqrt(k), (k, 1))) for _ in "ab"]
    ax = hist.axis.Regular(1, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=sparse)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, folds), "sig", "ch0", signal=True, fold_axis="mcfold")
    for i, up in enumerate(ups):
        tw.add_systematic(_fold_hist(ax, up), f"s{i}", "sig", "ch0", fold_axis="mcfold")
    fn = _write(tw, tmp_path, f"deviation_norm_{k}_{int(sparse)}.hdf5")

    dev = np.stack(
        [
            np.log(leave_one_out(up) / leave_one_out(folds))
            - np.log(up.sum(0) / folds.sum(0))
            for up in ups
        ]
    )  # [2, k, 1]
    norm = np.sqrt(k - 1.0) * np.sqrt(np.sum(dev**2, axis=0)).max()
    delta = np.stack([up / folds - (up / folds).mean(0) for up in ups])
    first_order = np.sqrt(np.sum(delta**2, axis=0)).max() / np.sqrt(k - 1.0)
    assert norm == pytest.approx(first_order / 1.02, rel=0.05)
    for tau, flagged in ((0.999 * norm, True), (1.001 * norm, False)):
        f = _fold_fitter(fn, tmp_path, "--mcStatFoldMaxDeviation", str(tau))
        assert bool(np.asarray(f.mcstat_fold_shared_templates).any()) == flagged


def make_few_event_toy(path, sparse=False, local=False):
    """'sig' (~1000 unit-weight MC events per bin and fold, folded 'tilt' with
    fold variations that differ by their MC noise only) and 'few', a background
    of a few unit-weight events per bin (kstat ~2, one fold often empty) with a
    folded 'onefew' that varies the events of one fold (+50%). With `local`,
    'few' is a single bin with four events per fold (above the writer's floor of
    3 for a fold's own variation, kstat 8 for the template), as a local nuisance
    (e.g. a scale factor of one eta-pt cell) sees it. Asimov data. Returns the
    filename."""
    nb, k = 5, 2
    rng = np.random.default_rng(7)
    sig = rng.poisson(1000.0, size=(k, nb)).astype(float)
    w = 1.0 + 0.1 * (np.linspace(0.0, 1.0, nb) - 0.5)
    sig_up = np.stack([rng.poisson(sig[i] * w) for i in range(k)]).astype(float)
    if local:
        few = np.zeros((k, nb))
        few[:, 1] = 4.0
    else:
        few = np.array([[0.0, 1.0, 2.0, 0.0, 1.0], [2.0, 1.0, 0.0, 3.0, 2.0]])
    few_up = few.copy()
    few_up[1] *= 1.5
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=sparse)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, sig.sum(0) + few.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, sig), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_process(_fold_hist(ax, few), "few", "ch0", fold_axis="mcfold")
    tw.add_systematic(_fold_hist(ax, sig_up), "tilt", "sig", "ch0", fold_axis="mcfold")
    tw.add_systematic(
        _fold_hist(ax, few_up), "onefew", "few", "ch0", fold_axis="mcfold"
    )
    name = f"few_event_{'local_' if local else ''}{'sp' if sparse else 'de'}.hdf5"
    return _write(tw, path, name)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_low_kstat_templates_leave_the_fold_structure(sparse, tmp_path):
    """With --mcStatFoldMinKstat, the few-event templates get 1/k of the full
    nominal in every fold and follow the full-sample variation: their replicas
    equal the full prediction at any parameter values. The well-measured
    templates keep their folds and their own fold variations."""
    fn = make_few_event_toy(tmp_path, sparse=sparse)
    f = _fold_fitter(fn, tmp_path, "--mcStatFoldMinKstat", "10", *NO_SHARING)
    procs = [p.decode() if isinstance(p, bytes) else str(p) for p in f.indata.procs]
    isig, ifew = procs.index("sig"), procs.index("few")
    flags = np.asarray(f.mcstat_fold_optout_templates)
    if sparse:
        rows = np.asarray(f.indata.norm.indices)
        flagged_procs = set(rows[flags, 1].tolist())
        assert flagged_procs == {ifew}
    else:
        flags = flags[: f.indata.nbins]
        assert flags[:, ifew].all() and not flags[:, isig].any()
    _set_param(f, "onefew", 2.0)
    _set_param(f, "tilt", 3.0)
    _, norm_full = f._compute_yields_noBBB(full=False, compute_norm=True)
    _, norm_r = f._compute_replica_yields(return_norm=True)
    nb = f.indata.nbins
    full = np.asarray(norm_full)[:nb]
    norm_r = np.asarray(norm_r)[:, :nb]
    np.testing.assert_allclose(
        norm_r[:, :, ifew], np.broadcast_to(full[None, :, ifew], (2, nb)), rtol=1e-12
    )
    assert np.abs(norm_r[:, :, isig] / full[None, :, isig] - 1.0).max() > 1e-4


def test_low_kstat_opt_out_keeps_the_objective_bounded(tmp_path):
    """Without protection the few-event template's fold variation makes the
    de-biased objective fall without bound along 'onefew'; once the template has
    left the fold structure the objective grows there like the ordinary one."""
    fn = make_few_event_toy(tmp_path, local=True)
    vals = {}
    for kmin in ("0", "10"):
        f = _fold_fitter(
            fn,
            tmp_path,
            "--mcStatFoldMinKstat",
            kmin,
            "--mcStatFoldBound",
            "0",
            *NO_SHARING,
        )
        out = []
        for th in (0.0, 5.0, 10.0, 20.0):
            _set_param(f, "onefew", th)
            out.append(float(f.loss_val_grad_hess()[0]))
        vals[kmin] = np.array(out)
    assert vals["0"][-1] < vals["0"][0] - 1e3
    assert np.all(np.diff(vals["10"]) > 0.0)


def make_additive_fold_toy(path, scale=1.0, noisy=False, k=2):
    """'sig' with k equal folds of 100 / k * scale per bin and additive ('normal')
    variations: a folded 'shift' of +4 / k * scale in each fold (+4 * scale in
    full) and a shared 'shared' of +4 * scale; with `noisy` (k = 2) a folded
    'noisy' whose fold shifts differ: [+12, -4] * scale in the first bin (fold
    deviation 0.16 relative to the fold-scale nominal) and [+4, 0] * scale in the
    others (0.04). Asimov data. Returns the filename."""
    nb = 3
    folds = np.full((k, nb), 100.0 / k * scale)
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    tw = TensorWriter(systematic_type="normal")
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, folds), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_systematic(
        _fold_hist(ax, folds + 4.0 / k * scale),
        "shift",
        "sig",
        "ch0",
        fold_axis="mcfold",
    )
    tw.add_systematic(_hist1d(ax, folds.sum(0) + 4.0 * scale), "shared", "sig", "ch0")
    if noisy:
        shifts = np.array([[12.0, 4.0, 4.0], [-4.0, 0.0, 0.0]]) * scale
        tw.add_systematic(
            _fold_hist(ax, folds + shifts), "noisy", "sig", "ch0", fold_axis="mcfold"
        )
    name = f"additive_folds_k{k}_s{scale}{'_noisy' if noisy else ''}.hdf5"
    return _write(tw, path, name)


@pytest.mark.parametrize("k", [2, 5])
@pytest.mark.parametrize(
    "protection",
    [("--mcStatFoldMinKstat", "1000"), ("--mcStatFoldMaxDeviation", "0.1")],
    ids=["min-kstat", "max-deviation"],
)
def test_fold_protections_keep_additive_variations_at_scale(protection, k, tmp_path):
    """With additive (normal) systematics a variation shared across folds is
    (k-1)/k of the full one in each leave-one-out sample. Both protections hand
    the samples that shared variation: the rescaled replicas follow the full
    prediction (104 for a +4 shift of 100). A shared systematic and a folded one
    without fold noise are no noisy templates."""
    f = _fold_fitter(make_additive_fold_toy(tmp_path, k=k), tmp_path, *protection)
    if protection[0] == "--mcStatFoldMaxDeviation":
        assert not np.asarray(f.mcstat_fold_shared_templates).any()
    else:
        assert np.asarray(f.mcstat_fold_optout_templates)[: f.indata.nbins].all()
    for syst in ("shift", "shared"):
        _set_param(f, "shift", 0.0)
        _set_param(f, "shared", 0.0)
        _set_param(f, syst, 1.0)
        n_r = np.asarray(f._compute_replica_yields())
        assert n_r.shape[0] == k
        np.testing.assert_allclose(n_r, 104.0, rtol=1e-12)


@pytest.mark.parametrize("scale", [1.0, 10.0])
def test_noisy_additive_fold_templates_take_the_shared_logk(scale, tmp_path):
    """The fold deviation of an additive variation is relative to the fold-scale
    nominal, so the threshold means the same at any yield: the bin whose fold
    shifts deviate by 8 events on 50 (0.16) takes the shared variation, the
    others (0.04) keep their own, for 10x the yields as well. A shared
    template's replicas then follow the full prediction."""
    fn = make_additive_fold_toy(tmp_path, scale=scale, noisy=True)
    f = _fold_fitter(fn, tmp_path, "--mcStatFoldMaxDeviation", "0.1")
    flags = np.asarray(f.mcstat_fold_shared_templates)[: f.indata.nbins, 0]
    assert flags.tolist() == [True, False, False]
    _set_param(f, "noisy", 1.0)
    n_r = np.asarray(f._compute_replica_yields())
    full = np.asarray(f._compute_yields_noBBB(full=False)[0])
    np.testing.assert_allclose(n_r[:, 0], full[0], rtol=1e-12)
    assert np.abs(n_r[:, 1:] - full[None, 1:]).max() > scale


def make_unequal_additive_fold_toy(path):
    """'sig' with k = 3 unequal folds [60, 30, 10] per bin and additive
    ('normal') variations: a folded 'shift' of +3 events in total split evenly
    (fold deviation 0 from the shared variation), and a folded 'noisy' whose
    fold shifts are [+1, +1, +1] in the first bin and [+7, -2, -2] in the
    second: the replica without fold 0 has 3/2 (-4) = -6 instead of +3, a
    deviation norm of sqrt(2) 9 / 100 = 0.127.
    Asimov data. Returns the filename."""
    nb, k = 2, 3
    folds = np.tile(np.array([[60.0], [30.0], [10.0]]), (1, nb))
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    tw = TensorWriter(systematic_type="normal")
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, folds), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_systematic(
        _fold_hist(ax, folds + 1.0), "shift", "sig", "ch0", fold_axis="mcfold"
    )
    shifts = np.array([[1.0, 7.0], [1.0, -2.0], [1.0, -2.0]])
    tw.add_systematic(
        _fold_hist(ax, folds + shifts), "noisy", "sig", "ch0", fold_axis="mcfold"
    )
    return _write(tw, path, "additive_unequal_folds.hdf5")


def test_noisy_additive_fold_templates_with_unequal_folds(tmp_path):
    """k = 3 and unequal folds: the additive variation split evenly is not
    flagged, the bin with a deviation norm of 0.127 is. The variation of each
    replica is then the full one (the shared variation, (k-1)/k of the full one,
    rescaled), there and for the evenly split variation."""
    fn = make_unequal_additive_fold_toy(tmp_path)
    f = _fold_fitter(fn, tmp_path, "--mcStatFoldMaxDeviation", "0.1")
    flags = np.asarray(f.mcstat_fold_shared_templates)[: f.indata.nbins, 0]
    assert flags.tolist() == [False, True]

    def yields(syst, theta):
        _set_param(f, "shift", 0.0)
        _set_param(f, "noisy", 0.0)
        _set_param(f, syst, theta)
        n_r = np.asarray(f._compute_replica_yields())
        full = np.asarray(f._compute_yields_noBBB(full=False)[0])
        return n_r, full

    h0, n0 = yields("shift", 0.0)
    for syst, bins in (("shift", [0, 1]), ("noisy", [1])):
        h1, n1 = yields(syst, 1.0)
        np.testing.assert_allclose(n1 - n0, 3.0, rtol=1e-12)
        np.testing.assert_allclose(h1[:, bins] - h0[:, bins], 3.0, rtol=1e-10)
    # without the protection the noisy bin keeps its own fold variations
    f = _fold_fitter(fn, tmp_path)
    h0, _ = yields("noisy", 0.0)
    h1, _ = yields("noisy", 1.0)
    np.testing.assert_allclose(h1[:, 1] - h0[:, 1], [7.5, 7.5, -6.0], rtol=1e-10)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_empty_replica_is_no_deviation(sparse, tmp_path):
    """For log_normal an empty replica predicts zero whatever its logk (written as
    0), so it does not count as a deviation: folds [100, 0, 0] with a +50%
    variation are not flagged at tau = 0.1 (the logk of the empty sample without
    fold 0 differs from the full one by log 1.5 = 0.41)."""
    nb = 3
    folds = np.array([[100.0] * nb, [0.0] * nb, [0.0] * nb])
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    tw = TensorWriter(sparse=sparse)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, folds), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_systematic(
        _fold_hist(ax, 1.5 * folds), "up", "sig", "ch0", fold_axis="mcfold"
    )
    fn = _write(tw, tmp_path, f"empty_replica_dev_{'sp' if sparse else 'de'}.hdf5")
    # chisq: a Poisson fit refuses the data in the empty replica
    f = _fold_fitter(fn, tmp_path, "--chisqFit", "--mcStatFoldMaxDeviation", "0.1")
    assert not np.asarray(f.mcstat_fold_shared_templates).any()


def make_asymmetric_fold_toy(path):
    """One bin, two folds of 1000 events, an asymmetric folded pair (up
    [e^0.12, e^-0.12] times the folds, down the nominal, symmetrize=None):
    the (logkavg, logkhalfdiff) deviations of a fold are equal, so their L2
    norm (0.090) understates the deviation of the exponent at theta = 1
    (0.127). Asimov data. Returns the filename."""
    ax = hist.axis.Regular(1, 0.0, 1.0, name="x")
    nom = np.full((2, 1), 1000.0)
    up = nom * np.exp([[0.12], [-0.12]])
    tw = TensorWriter()
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, nom.sum(0)), "ch0")
    tw.add_process(_fold_hist(ax, nom), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_systematic(
        [_fold_hist(ax, up), _fold_hist(ax, nom)],
        "asym",
        "sig",
        "ch0",
        fold_axis="mcfold",
        mirror=False,
        symmetrize=None,
    )
    return _write(tw, path, "asymmetric_folds.hdf5")


@pytest.mark.parametrize("tau, shared", [("0.1", True), ("0.13", False)])
def test_fold_deviation_norm_of_asymmetric_systematics(tau, shared, tmp_path):
    """For an asymmetric systematic the deviation norm adds the logkavg and
    logkhalfdiff deviations (theta and theta alpha(theta) multiply them), so it
    bounds the change of each fold's exponent per unit |theta| and is reached at
    theta = 1 here (0.1272): above the threshold of 0.1, not above 0.13."""
    fn = make_asymmetric_fold_toy(tmp_path)
    f = _fold_fitter(fn, tmp_path, "--mcStatFoldMaxDeviation", tau)
    assert bool(np.asarray(f.mcstat_fold_shared_templates).any()) == shared
    if shared:
        return
    # per fold |delta logkavg| + |delta logkhalfdiff| = |log(up_f / n_f) -
    # log(up / n)|, the down variation being the nominal
    norm = np.abs(np.array([0.12, -0.12]) - np.log(np.cosh(0.12)))
    worst = 0.0
    for theta in np.linspace(-3.0, 3.0, 25):
        _set_param(f, "asym", theta)
        d = np.abs(_fold_log_ratios(f)[:, 0, 0])
        assert np.all(d <= norm * abs(theta) * (1 + 1e-9) + 1e-12), (theta, d)
        if theta != 0:
            worst = max(worst, (d / (norm * abs(theta))).max())
    assert worst > 1 - 1e-6


def _proc_index(f, name):
    procs = [p.decode() if isinstance(p, bytes) else str(p) for p in f.indata.procs]
    return procs.index(name)


def make_low_kstat_toy(path, folded, systematic_type="log_normal", k=3, sparse=False):
    """'sig' (~300 unit-weight MC events per bin and fold, folded 'tilt') and
    'few', a background of a few weighted events per bin (full-sample kstat
    between 1 and 3) with a variation 'onefew' carried by part of its events.
    With `folded`, 'few' and 'onefew' carry the fold axis (all bins below a
    kstat of 10); otherwise they are added without folds. Data fluctuate about
    the nominal. Returns the filename."""
    nb = 6
    rng = np.random.default_rng(17)
    sig = rng.poisson(300.0, size=(k, nb)).astype(float)
    w = 1.0 + 0.1 * (np.linspace(0.0, 1.0, nb) - 0.5)
    sig_up = np.stack([rng.poisson(sig[i] * w) for i in range(k)]).astype(float)
    # unit-weight events of 'few' per fold; 'onefew' scales those of fold 0
    few = np.array(
        [[1, 0, 2, 1, 0, 1], [0, 2, 1, 0, 1, 1], [1, 1, 0, 2, 1, 0]], dtype=float
    )[:k]
    few_up = few.copy()
    few_up[0] *= 1.5
    ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
    tw = TensorWriter(systematic_type=systematic_type, sparse=sparse)
    tw.add_channel([ax], "ch0")
    data = sig.sum(0) + few.sum(0) + rng.normal(0.0, 15.0, nb).round()
    tw.add_data(_hist1d(ax, data), "ch0")
    tw.add_process(_fold_hist(ax, sig), "sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_systematic(_fold_hist(ax, sig_up), "tilt", "sig", "ch0", fold_axis="mcfold")
    if folded:
        tw.add_process(_fold_hist(ax, few), "few", "ch0", fold_axis="mcfold")
        tw.add_systematic(
            _fold_hist(ax, few_up), "onefew", "few", "ch0", fold_axis="mcfold"
        )
    else:
        tw.add_process(_hist1d(ax, few.sum(0)), "few", "ch0")
        tw.add_systematic(_hist1d(ax, few_up.sum(0)), "onefew", "few", "ch0")
    name = (
        f"low_kstat_{'folded' if folded else 'flat'}_{systematic_type}"
        f"{'_sp' if sparse else ''}.hdf5"
    )
    return _write(tw, path, name)


@pytest.mark.parametrize(
    "systematic_type, sparse",
    [("log_normal", False), ("normal", False), ("log_normal", True)],
    ids=["log_normal", "normal", "log_normal-sparse"],
)
def test_low_kstat_opt_out_equals_a_process_without_folds(
    systematic_type, sparse, tmp_path
):
    """A template taken out of the fold structure by --mcStatFoldMinKstat enters
    exactly as one of a process added without folds: the same objective, de-
    biased curvature and sandwich covariance, so no split variance is left on
    it, and the logk of an additive systematic is the shared 1/k of the full
    one. A process added without folds is not touched by the option."""
    kmin = ("--mcStatFoldMinKstat", "10")
    folded = make_low_kstat_toy(tmp_path, True, systematic_type, sparse=sparse)
    flat = make_low_kstat_toy(tmp_path, False, systematic_type, sparse=sparse)

    def state(fn, *extra):
        # away from the nominal point, where the split meat and the replicas'
        # residuals do not vanish
        f = _fold_fitter(fn, tmp_path, *extra)
        _set_param(f, "tilt", 0.7)
        _set_param(f, "onefew", -1.2)
        val, grad, h = f.loss_val_grad_hess()
        cov = np.asarray(f.cov_twohalf_sandwich(h))
        return f, (float(val), np.asarray(grad), np.asarray(h), cov)

    f_out, got_out = state(folded, *kmin)
    ifew, isig = _proc_index(f_out, "few"), _proc_index(f_out, "sig")
    flags = np.asarray(f_out.mcstat_fold_optout_templates)
    sumw2_folds = np.asarray(f_out.indata.sumw2_folds)
    if sparse:
        # [nnz] entries of the sparse norm
        procs_of = np.asarray(f_out.indata.norm.indices)[:, 1]
        few, sig = procs_of == ifew, procs_of == isig
        assert flags[few].all() and not flags[sig].any()
        assert not np.any(sumw2_folds[:, few])
    else:
        flags = flags[: f_out.indata.nbins]
        assert flags[:, ifew].all() and not flags[:, isig].any()
        assert not np.any(sumw2_folds[:, :, ifew])

    f_flat, got_flat = state(flat, *kmin)
    assert not np.asarray(f_flat.mcstat_fold_optout_templates).any()
    _, ref = state(flat)
    for got in (got_out, got_flat):
        for g, r in zip(got, ref):
            np.testing.assert_allclose(g, r, rtol=1e-10, atol=1e-12)
