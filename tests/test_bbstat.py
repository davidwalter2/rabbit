"""Unit tests for the standalone BinByBinStat module.

Constructs a minimal stand-in for ``FitInputData`` (``sumw``, ``sumw2``,
``dtype``, ``nbins``) so the BBB class can be exercised without
spinning up the full Fitter.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf

from rabbit.bbstat.bbstat import VALID_BIN_BY_BIN_STAT_TYPES, BinByBinStat
from rabbit.bbstat.formulas import solve_quad_eq


def _make_indata(sumw, sumw2):
    """Tiny FitInputData stand-in carrying just what BinByBinStat reads."""
    sumw = tf.constant(sumw, dtype=tf.float64)
    sumw2 = tf.constant(sumw2, dtype=tf.float64)
    nbins = int(sumw.shape[0])
    return SimpleNamespace(
        sumw=sumw,
        sumw2=sumw2,
        nbins=nbins,
        nbinsmasked=0,
        nbinsfull=nbins,
        dtype=tf.float64,
        norm=None,
        betavar=None,
    )


def _make_options(**kwargs):
    defaults = dict(
        noBinByBinStat=False,
        binByBinStatMode="lite",
        binByBinStatType="automatic",
        minBBKstat=0.0,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _make_bbstat(sumw, sumw2, **opts):
    indata = _make_indata(sumw, sumw2)
    options = _make_options(**opts)
    nobs_template = tf.zeros((indata.nbins,), dtype=tf.float64)
    return BinByBinStat(
        indata,
        options,
        chisqFit=False,
        covarianceFit=False,
        data_cov_inv=None,
        nobs_template=nobs_template,
    )


# --- solve_quad_eq -----------------------------------------------------------


def test_solve_quad_eq_simple_root():
    # x² - 5x + 6 = 0 → roots 2 and 3; positive root the function returns is 3.
    a, b, c = 1.0, -5.0, 6.0
    assert float(solve_quad_eq(a, b, c)) == pytest.approx(3.0)


def test_solve_quad_eq_lite_gamma_all_finite_variance():
    # Closed form for gamma+lite when all processes have finite variance:
    # β = (n + k·β0) / (N + k).
    # The new formula is: a·β² + b·β + c = 0 with
    #   a = N·(N + k), b = N·(0 - n - β0·k) + k·0 = -N·(n + β0·k), c = 0.
    # Positive root = (n + β0·k) / (N + k).
    n, N, k, beta0 = 50.0, 100.0, 25.0, 1.0
    a = N * (N + k)
    b = N * (0.0 - n - beta0 * k) + k * 0.0
    c = -beta0 * k * 0.0
    expected = (n + beta0 * k) / (N + k)
    got = float(solve_quad_eq(a, b, c))
    assert got == pytest.approx(expected)


# --- default_beta0 -----------------------------------------------------------


@pytest.mark.parametrize(
    "stat_type, expected_value",
    [("gamma", 1.0), ("normal-multiplicative", 1.0), ("normal-additive", 0.0)],
)
def test_default_beta0(stat_type, expected_value):
    bb = _make_bbstat(
        sumw=[10.0, 20.0],
        sumw2=[10.0, 20.0],
        binByBinStatType=stat_type,
    )
    assert np.allclose(bb.default_beta0().numpy(), expected_value)


# --- lbeta closed forms ------------------------------------------------------


def test_lbeta_at_beta_equal_beta0_is_zero_for_normal_types():
    """At β = β0 the constraint contribution is exactly 0 for normal forms."""
    for stat_type in ("normal-multiplicative", "normal-additive"):
        bb = _make_bbstat(
            sumw=[10.0, 20.0],
            sumw2=[10.0, 20.0],
            binByBinStatType=stat_type,
        )
        beta = bb.beta0
        val = bb.lbeta(beta).numpy()
        assert val == pytest.approx(0.0)


def test_lbeta_at_beta_equal_beta0_is_zero_for_gamma():
    """For gamma at β = β0 = 1 the offset form k·(β-β0) - k·β0·(log β - log β0)
    evaluates to k·0 - k·1·0 = 0."""
    bb = _make_bbstat(
        sumw=[10.0, 20.0],
        sumw2=[10.0, 20.0],
        binByBinStatType="gamma",
    )
    val = bb.lbeta(bb.beta0).numpy()
    assert val == pytest.approx(0.0)


def test_lbeta_normal_additive_quadratic():
    """L = 0.5 Σ (β - β0)² for additive normal."""
    bb = _make_bbstat(
        sumw=[10.0, 20.0],
        sumw2=[10.0, 20.0],
        binByBinStatType="normal-additive",
    )
    beta = tf.constant([0.5, -1.0], dtype=tf.float64)
    val = bb.lbeta(beta).numpy()
    expected = 0.5 * (0.5**2 + (-1.0) ** 2)
    assert val == pytest.approx(expected)


def test_lbeta_normal_multiplicative_quadratic_with_kstat():
    """L = Σ 0.5·(β - β0)²·k for multiplicative normal (in non-masked bins)."""
    bb = _make_bbstat(
        sumw=[10.0, 20.0],
        sumw2=[5.0, 10.0],
        binByBinStatType="normal-multiplicative",
    )
    # kstat = sumw² / sumw2 = [100/5, 400/10] = [20, 40]
    np.testing.assert_allclose(bb.kstat.numpy(), [20.0, 40.0])
    beta = tf.constant([1.1, 0.9], dtype=tf.float64)
    val = bb.lbeta(beta).numpy()
    expected = 0.5 * (0.01 * 20.0 + 0.01 * 40.0)
    assert val == pytest.approx(expected)


# --- masking and minBBKstat --------------------------------------------------


def test_betamask_when_sumw_or_sumw2_zero():
    bb = _make_bbstat(
        sumw=[10.0, 0.0, 20.0],
        sumw2=[10.0, 5.0, 0.0],
    )
    expected_mask = [False, True, True]
    np.testing.assert_array_equal(bb.betamask.numpy(), expected_mask)


def test_min_bb_kstat_extends_betamask():
    # kstat = sumw²/sumw2 = [4, 100, 100] → minBBKstat=10 masks first bin.
    bb = _make_bbstat(
        sumw=[2.0, 10.0, 10.0],
        sumw2=[1.0, 1.0, 1.0],
        minBBKstat=10.0,
    )
    expected_mask = [True, False, False]
    np.testing.assert_array_equal(bb.betamask.numpy(), expected_mask)


# --- selective lite-mode for zero-variance processes -------------------------


def test_proc_zero_var_mask_detection():
    """sumw2 == 0 entries are flagged as zero-variance and excluded from sumw."""
    sumw = np.array([[1.0, 5.0], [2.0, 0.0]], dtype=np.float64)
    sumw2 = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    bb = _make_bbstat(sumw=sumw, sumw2=sumw2, binByBinStatMode="lite")
    # First proc has finite variance (sumw2>0 in both rows), second is fully
    # zero-variance (sumw2=0).
    assert bb.proc_zero_var_mask is not None
    expected = sumw2 == 0.0
    np.testing.assert_array_equal(bb.proc_zero_var_mask.numpy(), expected)
    # Merged sumw should NOT include the zero-variance contribution.
    np.testing.assert_allclose(bb.sumw.numpy(), [1.0, 2.0])


def test_full_mode_skips_zero_var_detection():
    """In full mode there's no merging; per-(bin, proc) betamask handles the
    sumw2==0 entries individually."""
    sumw = np.array([[1.0, 5.0]], dtype=np.float64)
    sumw2 = np.array([[1.0, 0.0]], dtype=np.float64)
    bb = _make_bbstat(sumw=sumw, sumw2=sumw2, binByBinStatMode="full")
    assert bb.proc_zero_var_mask is None
    # betamask is (bin, proc) shape and True where sumw2==0 OR sumw==0.
    assert bb.betamask.shape == (1, 2)
    np.testing.assert_array_equal(bb.betamask.numpy(), [[False, True]])


# --- valid-types validation --------------------------------------------------


def test_invalid_stat_type_raises():
    with pytest.raises(RuntimeError):
        _make_bbstat(
            sumw=[10.0],
            sumw2=[10.0],
            binByBinStatType="banana",
        )


def test_valid_types_constant():
    assert "gamma" in VALID_BIN_BY_BIN_STAT_TYPES
    assert "normal-additive" in VALID_BIN_BY_BIN_STAT_TYPES
    assert "normal-multiplicative" in VALID_BIN_BY_BIN_STAT_TYPES


# --- statistical properties of the profiled gamma constraint -----------------
#
# The gamma constraint is the auxiliary-Poisson form Poisson(k·β0 | k·β),
# i.e. a Gamma(k·β0 + 1, k) prior on β (mode at β0, *not* mean at β0). That
# one extra power of β relative to a mean-β0 Gamma is exactly the Laplace
# term of the marginalisation, so in lite mode the analytic profile is not an
# approximation to the Poisson ⊗ Gamma likelihood — it *is* that likelihood.
# The tests below pin that down, because it is invisible in the code and is
# the reason the profiled fit carries no O(1/k) Neyman-Scott bias.


def _profile_lite(bb, mu, nobs):
    """Run the real analytic profile and return (nexp, beta)."""
    mu = np.atleast_1d(np.asarray(mu, dtype=np.float64))
    nobs = np.atleast_1d(np.asarray(nobs, dtype=np.float64))
    nexp, _, beta = bb.profile_and_apply(
        tf.constant(mu),
        tf.constant(mu[:, None]),
        tf.constant(nobs),
        None,
        tf.math.log(tf.constant(nobs)),
        profile=True,
        compute_norm=False,
        full=False,
    )
    return nexp.numpy(), beta.numpy()


def _profiled_nll_lite(bb, mu, nobs):
    """Poisson term (saturated-offset form, as the Fitter builds it) + lbeta(β̂)."""
    nexp, beta = _profile_lite(bb, mu, nobs)
    ln = np.sum(-nobs * (np.log(nexp) - np.log(nobs)) + nexp - nobs)
    return ln + float(bb.lbeta(tf.constant(beta)).numpy())


def test_gamma_lite_profiled_beta_closed_form():
    """β̂ = (n + k·β0) / (μ + k)."""
    sumw = np.array([100.0, 500.0, 40.0])
    sumw2 = np.array([2.0, 10.0, 16.0])
    nobs = np.array([95.0, 520.0, 33.0])
    bb = _make_bbstat(sumw=sumw, sumw2=sumw2, binByBinStatType="gamma")
    bb.beta0_default_assign()
    bb.beta_default_assign()
    k = sumw**2 / sumw2
    for scale in (0.8, 1.0, 1.3):
        mu = sumw * scale
        _, beta = _profile_lite(bb, mu, nobs)
        np.testing.assert_allclose(beta, (nobs + k) / (mu + k), rtol=1e-13)


def test_gamma_lite_profile_equals_negative_binomial():
    """The profiled gamma NLL is the exact Poisson ⊗ Gamma (negative binomial)
    likelihood, up to a constant independent of the expectation.

    ln L_p(μ) = n ln μ - (n+k) ln(μ+k) + const, i.e. NB(n; r=k, p=k/(k+μ)).
    If someone ever "corrects" the constraint to a mean-1 Gamma (β^{k-1}),
    or adds a Laplace/marginalisation term on top of the profile, this breaks.
    """
    nbinom = pytest.importorskip("scipy.stats").nbinom
    sumw = np.array([100.0, 500.0, 40.0, 1000.0])
    sumw2 = np.array([2.0, 10.0, 16.0, 1.0])
    nobs = np.array([95.0, 520.0, 33.0, 1010.0])
    k = sumw**2 / sumw2
    bb = _make_bbstat(sumw=sumw, sumw2=sumw2, binByBinStatType="gamma")
    bb.beta0_default_assign()
    bb.beta_default_assign()

    offsets = []
    for scale in (0.8, 0.95, 1.0, 1.05, 1.3):
        mu = sumw * scale
        got = _profiled_nll_lite(bb, mu, nobs)
        ref = -nbinom.logpmf(nobs, k, k / (k + mu)).sum()
        offsets.append(got - ref)
    # difference must be a constant (μ-independent), i.e. the two agree on
    # every likelihood ratio
    assert np.allclose(offsets, offsets[0], atol=1e-8)


def test_gamma_lite_profile_residual_is_linear_and_unbiased():
    """E[μ·β̂ - n] = 0 exactly, over both the data and the MC throw.

    μ·β̂ - n is the per-bin profile score (envelope theorem), so a zero
    expectation means the profiled fit has no Neyman-Scott bias for *any*
    model parameter. It holds because the residual is k(μ-n)/(μ+k), linear
    in n, and linear in the MC count once μ = ν·m/K and k = m are inserted.
    """
    poisson = pytest.importorskip("scipy.stats").poisson

    # exact algebraic identity first
    sumw, sumw2, nobs = np.array([80.0]), np.array([4.0]), np.array([91.0])
    bb = _make_bbstat(sumw=sumw, sumw2=sumw2, binByBinStatType="gamma")
    bb.beta0_default_assign()
    bb.beta_default_assign()
    k = sumw**2 / sumw2
    mu = sumw * 1.1
    nexp, _ = _profile_lite(bb, mu, nobs)
    np.testing.assert_allclose(nexp - nobs, k * (mu - nobs) / (mu + k), rtol=1e-13)

    # and the exact double-Poisson expectation: data n ~ Pois(nu),
    # MC m ~ Pois(K) with template w = nu·m/K so that kstat = m
    nu, K = 30.0, 40.0
    n = np.arange(0, 120, dtype=np.float64)
    m = np.arange(1, 140, dtype=np.float64)
    N, M = np.meshgrid(n, m, indexing="ij")
    w = poisson.pmf(n, nu)[:, None] * poisson.pmf(m, K)[None, :]
    mu_grid = nu * M / K  # expectation at the true parameter
    resid = mu_grid * (N + M) / (mu_grid + M) - N  # μ·β̂ - n
    assert float((w * resid).sum()) == pytest.approx(0.0, abs=1e-9)


def test_normal_multiplicative_lite_profile_is_biased():
    """The Gaussian approximation does *not* share that property.

    Documented rather than fixed: E[μ·β̂ - n] = -[ρ/(1+ρ)]² events per bin
    with ρ = ν/k, which is why 'automatic' selects gamma in both modes.
    """
    poisson = pytest.importorskip("scipy.stats").poisson
    nu, K = 30.0, 40.0
    n = np.arange(0, 120, dtype=np.float64)
    m = np.arange(1, 140, dtype=np.float64)
    N, M = np.meshgrid(n, m, indexing="ij")
    w = poisson.pmf(n, nu)[:, None] * poisson.pmf(m, K)[None, :]
    mu_grid = nu * M / K
    # β̂ from k·β² + (μ - k·β0)·β - n = 0, the closed form the lite branch solves
    beta = ((M - mu_grid) + np.sqrt((M - mu_grid) ** 2 + 4 * M * N)) / (2 * M)
    bias = float((w * (mu_grid * beta - N)).sum())
    rho = nu / K
    assert bias == pytest.approx(-((rho / (1 + rho)) ** 2), rel=2e-2)
    assert bias < -1e-3  # unambiguously nonzero, unlike the gamma case


def test_automatic_type_is_gamma_in_both_modes():
    """'automatic' must not fall back to the biased Gaussian form in full mode."""
    for mode in ("lite", "full"):
        bb = _make_bbstat(
            sumw=np.array([[10.0, 5.0]]),
            sumw2=np.array([[10.0, 5.0]]),
            binByBinStatType="automatic",
            binByBinStatMode=mode,
        )
        assert bb.binByBinStatType == "gamma"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
