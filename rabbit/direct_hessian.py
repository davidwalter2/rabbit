"""Direct GPU/CPU-friendly analytical Hessian and Fisher matrix computation.

For dense binned likelihoods (Poisson or chi-square, with no bin-by-bin stat or
static Beeston-Barlow lite, optional smooth/unsmoothed ABCD or general
ParamModel, and optional k-fold MC-stat de-biasing), the exact Hessian is a
handful of dense BLAS DGEMM calls rather than O(npar) autodiff HVP passes:

    H = J^T W J  +  sum_p E_p^T diag(g_p * mu_p) E_p  +  diag(m'' term) + H_prior

On a Tesla V100 for a 17,280-bin, 7,901-parameter WMass SmoothExtendedABCD fit,
this computes the exact full Hessian (agreeing with reverse-over-reverse
autodiff to ~1e-12 relative) in ~1.3 s on device versus 10-25 s via batched
HVPs, and the Gauss-Newton Fisher matrix in ~0.2 s versus ~30 s.

Any configuration outside the supported subset automatically falls back to the
standard autodiff / batched-HVP implementation in :class:`rabbit.fitter.Fitter`.
"""

import inspect
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tensorflow as tf

from rabbit import packed_hessian
from rabbit.param_models.abcd_model import ABCD
from rabbit.param_models.extended_abcd_model import ExtendedABCD
from rabbit.param_models.smooth_abcd_model import SmoothABCD
from rabbit.param_models.smooth_extended_abcd_model import SmoothExtendedABCD


def _unwrap_param_model(pm):
    return getattr(pm, "_inner", pm)


def _is_fast_abcd_model(pm):
    """Whether ``pm`` is one of the single-process block-decoupled ABCD models."""
    pm = _unwrap_param_model(pm)
    return isinstance(pm, (SmoothExtendedABCD, SmoothABCD, ExtendedABCD, ABCD))


def _regularizer_supports_direct_hessian(reg):
    """Whether ``reg`` is parameter-only and exposes ``compute_nll_penalty_hessian(params, n_out=...)``."""
    if getattr(reg, "needs_observables", True):
        return False
    fn = getattr(reg, "compute_nll_penalty_hessian", None)
    if not callable(fn):
        return False
    params = inspect.signature(fn).parameters
    p_nout = params.get("n_out")
    if p_nout is not None and p_nout.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _add_regularizer_hessians(fitter, H, n_out):
    """Add parameter-only regularizer Hessians scaled by ``exp(2 * tau)``."""
    if len(fitter.regularizers) == 0:
        return H
    if not getattr(fitter, "_regularizers_armed", False):
        raise RuntimeError(
            "Regularizers not armed; call arm_regularizers() "
            "after attaching them (defaultassign does this)."
        )
    reg_scale = tf.exp(2 * tf.identity(fitter.tau))
    x_eff = tf.identity(fitter.get_x())
    for reg in fitter.regularizers:
        H = H + reg_scale * reg.compute_nll_penalty_hessian(x_eff, n_out=n_out)
    return H


def can_use_direct_hessian(fitter):
    """Return True when the direct analytical Hessian covers ``fitter`` exactly."""
    if not getattr(fitter, "use_direct_hessian", True):
        return False
    if fitter.indata.sparse:
        return False
    if fitter.covarianceFit:
        return False
    if not all(_regularizer_supports_direct_hessian(r) for r in fitter.regularizers):
        return False
    if fitter.external_terms or fitter.mcstat_terms or fitter.unbinned_terms:
        return False
    if getattr(fitter.indata, "measured_response", None):
        return False
    if fitter._mcstat_fold_override is not None:
        return False
    if fitter.mcstat_debias_active and not fitter._mcstat_debias_suspended:
        if not fitter._fold_debias_active():
            return False
    if fitter.bbstat.enabled:
        if fitter.bbstat.binByBinStatMode != "lite" or fitter.bbstat.dynamic:
            return False
    # For small non-ABCD ParamModels we fall back if nparams > 0 and not fast ABCD
    # (unless nparams == 0, e.g. Ones, which is pure systematics).
    pm = _unwrap_param_model(fitter.param_model)
    nmodel = pm.nparams
    if nmodel > 0 and not _is_fast_abcd_model(pm):
        return False
    # Fast ABCD path assumes every region is active in non-full mode
    if nmodel > 0 and not all(pm._active_nonfull.values()):
        return False
    return True


def _mthetaalpha_derivs(fitter, theta):
    """Return (mthetaalpha, d1_asym, d2_asym) for systematic interpolation.

    For symmetric tensors: mthetaalpha = theta[:, None], d1 = None, d2 = None.
    For asymmetric tensors: logsnorm = L_0 * theta + L_1 * f(theta) with
    f(theta) = theta * alpha(theta); returns d1 = f'(theta), d2 = f''(theta),
    both shape [nsyst].
    """
    if fitter.indata.symmetric_tensor:
        return tf.reshape(theta, [fitter.indata.nsyst, 1]), None, None

    def _f(th):
        twox = 2.0 * th
        twox2 = twox * twox
        alpha = 0.125 * twox * (twox2 * (3.0 * twox2 - 10.0) + 15.0)
        alpha = tf.clip_by_value(alpha, -1.0, 1.0)
        return th * alpha

    with tf.GradientTape() as t2:
        t2.watch(theta)
        with tf.GradientTape() as t1:
            t1.watch(theta)
            fval = _f(theta)
        d1 = t1.gradient(fval, theta)
    d2 = t2.gradient(d1, theta)
    mthetaalpha = tf.reshape(
        tf.stack([theta, fval], axis=0), [2 * fitter.indata.nsyst, 1]
    )
    return mthetaalpha, d1, d2


def _bound_fold_derivs(fitter, d):
    """Return (b(d), b'(d), b''(d)) for ``_bound_fold_deviation``."""
    kappa = fitter.mcstat_fold_bound
    if kappa <= 0.0:
        return d, tf.ones_like(d), tf.zeros_like(d)
    inv_k = tf.constant(1.0 / kappa, dtype=d.dtype)
    u = d * inv_k
    if fitter.mcstat_fold_bound_form == "tanh":
        th = tf.math.tanh(u)
        sech2 = 1.0 - th * th
        return kappa * th, sech2, -2.0 * inv_k * sech2 * th
    # taper: d / (1 + u^2)
    u2 = u * u
    denom = 1.0 + u2
    inv_d = 1.0 / denom
    inv_d2 = inv_d * inv_d
    b = d * inv_d
    b1 = (1.0 - u2) * inv_d2
    b2 = 2.0 * u * (u2 - 3.0) * inv_k * inv_d2 * inv_d
    return b, b1, b2


class _ReplicaExponents:
    """The exponents of the k leave-one-out replicas with bounded split logk
    (log_normal, Fitter._bound_fold_deviation) and their derivatives.

    With E_r, E the exponents of replica r and of the full sample per (bin,
    process), x_r = E_r - E the deviations and c_r = dx_r / dtheta their slopes,
    the bounded exponent is E + d_r. For k = 2 each half has d_r = b(x_r) of its
    own deviation. For k > 2 (taper) d_r = phi(t) x_r with one factor for all the
    replicas of a template, phi = 1 / (1 + t / kappa^2), t = w sum_r x_r^2,
    w = (k-1)/k; with R = dt / dtheta = 2 w sum_g x_g c_g

        dd_r   = phi c_r + x_r phi' R
        d2 d_r = phi' (R c_r^T + c_r R^T)
                 + x_r (phi'' R R^T + 2 w phi' sum_g c_g c_g^T)
                 + diag(f'') (the same linear combination as dd_r of the
                              logkhalfdiff columns, asymmetric tensors)."""

    def __init__(self, builder, logk_full, mthetaalpha, d1_asym):
        fitter = builder.fitter
        self.builder = builder
        self.k = k = fitter.n_folds
        self.nbins = nbins = fitter.indata.nbins
        self.sym = fitter.indata.symmetric_tensor
        self.logk = fitter.logk_folds
        self.logk_full = logk_full
        self.d1_asym = d1_asym
        self.w = (k - 1.0) / k
        nproc = fitter.indata.nproc

        def exponent(lk):
            return tf.reshape(
                tf.matmul(tf.reshape(lk, [nbins * nproc, -1]), mthetaalpha),
                [nbins, nproc],
            )

        full = exponent(logk_full)
        self.x = [exponent(self.logk[r, :nbins]) - full for r in range(k)]
        if k == 2:
            derivs = [_bound_fold_derivs(fitter, x) for x in self.x]
            self.logsnorm = [full + d[0] for d in derivs]
            self.b1 = [d[1] for d in derivs]
            self.b2 = [d[2] for d in derivs]
        else:
            if fitter.mcstat_fold_bound_form != "taper":
                raise NotImplementedError(
                    "Direct k-fold Hessian with k > 2 folds: taper bound only"
                )
            inv = 1.0 / fitter.mcstat_fold_bound**2
            t = self.w * tf.add_n([tf.square(x) for x in self.x])
            self.phi = 1.0 / (1.0 + inv * t)
            self.phi1 = -inv * tf.square(self.phi)
            self.phi2 = 2.0 * inv**2 * self.phi**3
            self.logsnorm = [full + self.phi * x for x in self.x]
        self._dt = {}

    def _part(self, lk, p, n, part):
        """[nbins, n] columns of process p from logk `lk` [nbins, nproc, ...]:
        the slope d(exponent) / d(theta), or the logkhalfdiff columns"""
        if part == "halfdiff":
            return lk[:, p, 1, :n]
        if self.sym:
            return self.builder._effective_proc_logk(lk[:, p, :n], None)
        return self.builder._effective_proc_logk(lk[:, p, :, :n], self.d1_asym[:n])

    def _deviation(self, r, p, n, part, full):
        # the slice of one process only: logk_folds[r] is as large as logk
        lk = self.logk[r, : self.nbins, p : p + 1]
        return self._part(lk, 0, n, part) - full

    def _dt_columns(self, p, n, part, full):
        """R = dt / dtheta of process p, [nbins, n] (kept: used by all replicas)"""
        key = (p, n, part)
        if key not in self._dt:
            self._dt[key] = (2.0 * self.w) * tf.add_n(
                [
                    self.x[g][:, p : p + 1] * self._deviation(g, p, n, part, full)
                    for g in range(self.k)
                ]
            )
        return self._dt[key]

    def columns(self, r, p, n, part="slope"):
        """d(bounded exponent of replica r, process p) / d(theta[:n]), [nbins, n],
        or the same combination of the logkhalfdiff columns"""
        full = self._part(self.logk_full, p, n, part)
        dev = self._deviation(r, p, n, part, full)
        if self.k == 2:
            return full + self.b1[r][:, p : p + 1] * dev
        xphi1 = (self.x[r] * self.phi1)[:, p : p + 1]
        return (
            full
            + self.phi[:, p : p + 1] * dev
            + xphi1 * self._dt_columns(p, n, part, full)
        )

    def second_order(self, p, n, weights):
        """sum_r sum_b weights[r]_b d2 d_r / dtheta^2 of process p, [n, n], without
        the diagonal term of the asymmetric interpolation"""
        full = self._part(self.logk_full, p, n, "slope")
        c = [self._deviation(r, p, n, "slope", full) for r in range(self.k)]

        def outer(a, b, w=None):
            return tf.matmul(a, b if w is None else b * w[:, None], transpose_a=True)

        if self.k == 2:
            return tf.add_n(
                [outer(c[r], c[r], weights[r] * self.b2[r][:, p]) for r in range(2)]
            )
        s = tf.add_n([weights[r] * self.x[r][:, p] for r in range(self.k)])
        u = tf.add_n([weights[r][:, None] * c[r] for r in range(self.k)])
        dt = self._dt_columns(p, n, "slope", full)
        half = outer(
            dt,
            self.phi1[:, p : p + 1] * u + (0.5 * s * self.phi2[:, p])[:, None] * dt,
        )
        w = 2.0 * self.w * self.phi1[:, p] * s
        return half + tf.transpose(half) + tf.add_n([outer(cg, cg, w) for cg in c])


def _mcstat_bb_compensator_from_muv(fitter, mu_v, meat=False):
    """Exact bin-by-bin stat compensator for static lite mode as a function of mu_v.

    Matches Fitter._compute_mcstat_bb_compensator identically (where in static
    lite mode u = sqrt(varbeta) / sumw * n_active = scale * mu_v).
    """
    bb = fitter.bbstat
    nb = fitter.indata.nbins
    ok_b = ~bb.betamask[:nb]
    scale = tf.sqrt(tf.where(ok_b, bb.varbeta[:nb], 0.0)) / tf.where(
        ok_b, bb.sumw[:nb], 1.0
    )
    u = tf.where(ok_b, scale * mu_v, 0.0)
    vref = fitter.mcstat_bb_vref
    ok_v = vref > 0.0
    vref_safe = tf.where(ok_v, vref, tf.ones_like(vref))
    V = tf.where(ok_v, fitter.mcstat_bb_dref + u * u, vref_safe)
    if fitter._fold_debias_active() and not meat:
        terms = fitter.mcstat_bb_dref * (1.0 / vref_safe - 1.0 / V)
    else:
        terms = tf.math.log(V / vref_safe)
    return 0.5 * tf.reduce_sum(tf.where(ok_v, terms, 0.0))


def _bin_loss_derivs(
    fitter,
    mu_bp,
    profile,
    fixed_beta=None,
    add_ubeta=True,
    unit_vc=None,
    comp_weight=0.0,
    comp_meat=False,
):
    """Exact per-bin 1st and 2nd derivatives of (ln + lbeta [+ comp]) w.r.t. (mu_v, mu_c).

    Returns (g_v, g_c, w_vv, w_vc, w_cc, zv_mask). When there is no
    proc_zero_var_mask, g_c = w_vc = w_cc = zv_mask = None.
    """
    nbins = fitter.indata.nbins
    has_zv = fitter.bbstat.enabled and (fitter.bbstat.proc_zero_var_mask is not None)
    add_comp = (comp_weight is not None) and (
        getattr(fitter, "mcstat_bb_vref", None) is not None
    )
    if isinstance(comp_weight, (int, float)) and comp_weight == 0.0:
        add_comp = False
    if has_zv:
        zv_mask = fitter.bbstat.proc_zero_var_mask[:nbins]
        unit_v, unit_c = unit_vc
        mu_v0 = tf.reduce_sum(tf.where(zv_mask, tf.zeros_like(mu_bp), mu_bp), axis=-1)
        mu_c0 = tf.reduce_sum(tf.where(zv_mask, mu_bp, tf.zeros_like(mu_bp)), axis=-1)

        with tf.GradientTape(persistent=True) as t2:
            t2.watch([mu_v0, mu_c0])
            with tf.GradientTape(persistent=True) as t1:
                t1.watch([mu_v0, mu_c0])
                norm_syn = mu_v0[:, None] * unit_v + mu_c0[:, None] * unit_c
                nexp_out, _, beta = fitter.bbstat.profile_and_apply(
                    mu_v0 + mu_c0,
                    norm_syn,
                    fitter.nobs,
                    fitter.varnobs,
                    fitter.lognobs,
                    profile=profile,
                    compute_norm=False,
                    full=False,
                    fixed_beta=fixed_beta,
                    add_ubeta=add_ubeta,
                )
                loss_vc = fitter._compute_ln(nexp_out[:nbins]) + fitter._compute_lbeta(
                    beta
                )
                if add_comp:
                    loss_vc = loss_vc + tf.cast(
                        comp_weight, mu_v0.dtype
                    ) * _mcstat_bb_compensator_from_muv(fitter, mu_v0, meat=comp_meat)
            g_v = t1.gradient(loss_vc, mu_v0)
            g_c = t1.gradient(loss_vc, mu_c0)
        w_vv = t2.gradient(g_v, mu_v0)
        w_vc = t2.gradient(g_v, mu_c0)
        w_cc = t2.gradient(g_c, mu_c0)
        del t1, t2
        return g_v, g_c, w_vv, w_vc, w_cc, zv_mask

    mu0 = tf.reduce_sum(mu_bp, axis=-1)
    with tf.GradientTape() as t2:
        t2.watch(mu0)
        with tf.GradientTape() as t1:
            t1.watch(mu0)
            if fitter.bbstat.enabled:
                nexp_out, _, beta = fitter.bbstat.profile_and_apply(
                    mu0,
                    None,
                    fitter.nobs,
                    fitter.varnobs,
                    fitter.lognobs,
                    profile=profile,
                    compute_norm=False,
                    full=False,
                    fixed_beta=fixed_beta,
                    add_ubeta=add_ubeta,
                )
                loss_v = fitter._compute_ln(nexp_out[:nbins]) + fitter._compute_lbeta(
                    beta
                )
            else:
                loss_v = fitter._compute_ln(mu0)
            if add_comp:
                loss_v = loss_v + tf.cast(
                    comp_weight, mu0.dtype
                ) * _mcstat_bb_compensator_from_muv(fitter, mu0, meat=comp_meat)
        g_v = t1.gradient(loss_v, mu0)
    w_vv = t2.gradient(g_v, mu0)
    return g_v, None, w_vv, None, None, None


class DirectHessianBuilder:
    """Caches tiny index/mask tensors and compiled TF functions for direct Hessians."""

    def __init__(self, fitter, bin_offset=0, parent=None):
        self.fitter = fitter
        self.bin_offset = int(bin_offset)
        nbins = fitter.indata.nbins
        dtype = fitter.indata.dtype
        self.has_zv = (
            nbins > 0
            and fitter.bbstat.enabled
            and (fitter.bbstat.proc_zero_var_mask is not None)
        )
        if self.has_zv:
            zv_mask = fitter.bbstat.proc_zero_var_mask[:nbins]
            zv_f = tf.cast(zv_mask, dtype)
            av_f = 1.0 - zv_f
            self.unit_vc = (
                tf.math.divide_no_nan(
                    av_f, tf.reduce_sum(av_f, axis=-1, keepdims=True)
                ),
                tf.math.divide_no_nan(
                    zv_f, tf.reduce_sum(zv_f, axis=-1, keepdims=True)
                ),
            )
        else:
            self.unit_vc = None

        self.abcd_info = (
            self._init_abcd_info(
                fitter.param_model, bin_offset=self.bin_offset, nbins=nbins
            )
            if nbins > 0
            else None
        )
        # Per-process sparsity metadata (computed once on device, ~50 ms):
        # detect processes with few active systematic columns (e.g. Fake),
        # zero trailing/leading columns, sparse nonzero norm rows (e.g. Wmunu
        # in Z-only shards), or zero fold differences so we skip redundant DGEMMs.
        nproc = fitter.indata.nproc
        nsyst = fitter.indata.nsyst
        self.proc_active_cols = []
        self.proc_col_span = []
        self.proc_active_rows = []
        self.proc_has_fold_diff = []
        self.proc_has_split_var = []
        self.proc_has_zv = []
        if nbins > 0:
            logk_real = fitter.logk[:nbins]
            norm_real = fitter.indata.norm[:nbins]
            sym = fitter.indata.symmetric_tensor
            log_normal = fitter.indata.systematic_type == "log_normal"
            sw2f = getattr(fitter.indata, "sumw2_folds", None)
            zv_full = fitter.bbstat.proc_zero_var_mask[:nbins] if self.has_zv else None
            for p in range(nproc):
                sub = logk_real[:, p, :] if sym else logk_real[:, p, :, :]
                nz_mask = tf.reduce_any(
                    tf.not_equal(sub, 0.0), axis=0 if sym else (0, 1)
                )
                cols = np.where(nz_mask.numpy())[0]
                if len(cols) == 0:
                    self.proc_active_cols.append(np.empty(0, dtype=np.int32))
                    self.proc_col_span.append(None)
                elif len(cols) <= max(64, nsyst // 4):
                    self.proc_active_cols.append(cols.astype(np.int32))
                    self.proc_col_span.append(None)
                else:
                    self.proc_active_cols.append(None)
                    c_lo, c_hi = int(cols[0]), int(cols[-1]) + 1
                    if (c_hi - c_lo) <= int(0.85 * nsyst):
                        self.proc_col_span.append((c_lo, c_hi))
                    else:
                        self.proc_col_span.append(None)
                if log_normal:
                    nz_rows = np.where(tf.not_equal(norm_real[:, p], 0.0).numpy())[0]
                    if len(nz_rows) == 0:
                        self.proc_active_rows.append(tf.constant([], dtype=tf.int32))
                    elif len(nz_rows) <= nbins // 2:
                        self.proc_active_rows.append(
                            tf.constant(nz_rows.astype(np.int32), dtype=tf.int32)
                        )
                    else:
                        self.proc_active_rows.append(None)
                else:
                    self.proc_active_rows.append(None)
                has_fd = False
                if getattr(fitter, "logk_folds", None) is not None:
                    lkf_p = (
                        fitter.logk_folds[:, :nbins, p, :]
                        if sym
                        else fitter.logk_folds[:, :nbins, p, :, :]
                    )
                    has_fd = bool(
                        tf.reduce_any(tf.not_equal(lkf_p, sub[None, ...])).numpy()
                    )
                self.proc_has_fold_diff.append(has_fd)
                has_sv = False
                if sw2f is not None and int(sw2f.shape[0]) >= 2:
                    v_p = sw2f[:, :nbins, p]
                    pos_cnt = tf.reduce_sum(tf.cast(v_p > 0.0, tf.int32), axis=0)
                    has_sv = bool(tf.reduce_any(pos_cnt >= 2).numpy())
                self.proc_has_split_var.append(has_sv)
                self.proc_has_zv.append(
                    bool(tf.reduce_any(zv_full[:, p]).numpy()) if self.has_zv else False
                )

        self.packed_processes = {}
        self.packed_jacobian = None
        # Restrict the extra planning pass to large dense contractions.
        owner = fitter if parent is None else parent
        packing = getattr(owner, "hessian_packing", "off")
        if (
            nbins > 0
            and sym
            and log_normal
            and packing != "off"
            and packed_hessian.large_enough(nbins, nsyst)
        ):
            channel_info = getattr(owner.indata, "channel_info", {})
            cuts = {ch["stop"] - self.bin_offset for ch in channel_info.values()}
            edges = [0] + sorted(i for i in cuts if 0 < i < nbins) + [nbins]
            if packing == "compact":
                edges = [0, nbins]
            elif len(edges) > 9:
                edges = np.linspace(0, nbins, 9, dtype=int).tolist()
            self.packed_processes, self.packed_jacobian = packed_hessian.make_plans(
                logk_real,
                norm_real,
                edges,
                self.proc_active_cols,
                self.proc_col_span,
                self.proc_active_rows,
            )

        # Small compiled autodiff kernels (kept small so outer term/process loops
        # run eagerly with strict sequential VRAM lifecycle and near-zero trace time).
        self._bin_derivs_fns = {}
        self._mthetaalpha_fn = tf.function(
            lambda th: _mthetaalpha_derivs(self.fitter, th), jit_compile=False
        )
        self._abcd_derivs_fn = (
            tf.function(self._abcd_slice_derivs_impl, jit_compile=False)
            if self.abcd_info is not None
            else None
        )
        self._param_compute_fn = (
            tf.function(
                lambda ap: self.fitter.param_model.compute(ap, full=False),
                jit_compile=False,
            )
            if (self.abcd_info is not None or fitter.param_model.nparams == 0)
            else None
        )

    @staticmethod
    def _init_abcd_info(pm, bin_offset=0, nbins=None):
        pm = _unwrap_param_model(pm)
        if not _is_fast_abcd_model(pm):
            return None
        is_ext = isinstance(pm, (SmoothExtendedABCD, ExtendedABCD))
        is_smooth = isinstance(pm, (SmoothExtendedABCD, SmoothABCD))
        reg_order = ["A", "B", "C", "D", "Ax", "Bx"] if is_ext else ["A", "B", "C", "D"]
        n_free_reg = 5 if is_ext else 3
        n_tot_reg = len(reg_order)
        if is_smooth:
            n_outer = pm.n_outer
            n_smooth = pm.n_smooth
            nc = pm.order + 1
        else:
            n_outer = pm.n_bins
            n_smooth = 1
            nc = 1
        bin_idx_r = np.array(
            [[b for b, _ in pm._idx[r]] for r in reg_order], dtype=np.int32
        ).reshape(n_tot_reg, n_outer, n_smooth)
        bin_idx_np = np.transpose(bin_idx_r, [1, 0, 2]).reshape(
            n_outer, n_tot_reg * n_smooth
        )
        in_shard_mask = None
        if nbins is not None and (bin_offset != 0 or nbins != pm.indata.nbins):
            local = bin_idx_np - int(bin_offset)
            in_shard = (local >= 0) & (local < int(nbins))
            if not np.any(in_shard):
                return None
            if np.all(in_shard):
                bin_idx_np = local.astype(np.int32)
            else:
                bin_idx_np = np.clip(local, 0, int(nbins) - 1).astype(np.int32)
                in_shard_mask = tf.constant(in_shard, dtype=pm.indata.dtype)
        bin_idx_m = tf.constant(bin_idx_np, dtype=tf.int32)
        return {
            "is_ext": is_ext,
            "is_smooth": is_smooth,
            "n_free_reg": n_free_reg,
            "n_tot_reg": n_tot_reg,
            "n_outer": n_outer,
            "n_smooth": n_smooth,
            "nc": nc,
            "p_idx": getattr(pm, "_proc_idx", int(pm._idx["A"][0][1])),
            "bin_idx_m": bin_idx_m,
            "in_shard_mask": in_shard_mask,
        }

    def _bin_derivs(
        self,
        mu_bp,
        profile,
        fixed_beta=None,
        add_ubeta=True,
        comp_weight=0.0,
        comp_meat=False,
    ):
        has_fb = fixed_beta is not None
        has_cw = comp_weight != 0.0
        key = (bool(profile), has_fb, bool(add_ubeta), has_cw, bool(comp_meat))
        fn = self._bin_derivs_fns.get(key)
        if fn is None:
            prof = bool(profile)
            au = bool(add_ubeta)
            cm = bool(comp_meat)
            if has_fb:
                if has_cw:
                    fn = tf.function(
                        lambda m, fb, cw: _bin_loss_derivs(
                            self.fitter,
                            m,
                            profile=prof,
                            fixed_beta=fb,
                            add_ubeta=au,
                            unit_vc=self.unit_vc,
                            comp_weight=cw,
                            comp_meat=cm,
                        ),
                        jit_compile=False,
                    )
                else:
                    fn = tf.function(
                        lambda m, fb: _bin_loss_derivs(
                            self.fitter,
                            m,
                            profile=prof,
                            fixed_beta=fb,
                            add_ubeta=au,
                            unit_vc=self.unit_vc,
                            comp_weight=0.0,
                            comp_meat=cm,
                        ),
                        jit_compile=False,
                    )
            else:
                if has_cw:
                    fn = tf.function(
                        lambda m, cw: _bin_loss_derivs(
                            self.fitter,
                            m,
                            profile=prof,
                            fixed_beta=None,
                            add_ubeta=au,
                            unit_vc=self.unit_vc,
                            comp_weight=cw,
                            comp_meat=cm,
                        ),
                        jit_compile=False,
                    )
                else:
                    fn = tf.function(
                        lambda m: _bin_loss_derivs(
                            self.fitter,
                            m,
                            profile=prof,
                            fixed_beta=None,
                            add_ubeta=au,
                            unit_vc=self.unit_vc,
                            comp_weight=0.0,
                            comp_meat=cm,
                        ),
                        jit_compile=False,
                    )
            self._bin_derivs_fns[key] = fn
        if has_fb:
            return (
                fn(mu_bp, fixed_beta, tf.constant(comp_weight, mu_bp.dtype))
                if has_cw
                else fn(mu_bp, fixed_beta)
            )
        return fn(mu_bp, tf.constant(comp_weight, mu_bp.dtype)) if has_cw else fn(mu_bp)

    def _abcd_slice_derivs(self, all_params, gy_m):
        return self._abcd_derivs_fn(all_params, gy_m)

    def _abcd_slice_derivs_impl(self, all_params, gy_m):
        """Per-outer-slice Jacobian J_r [n_outer, n_tot_reg*n_smooth, n_free_reg*nc]
        and 2nd-order term H_2nd_m [n_outer, n_free_reg*nc, n_free_reg*nc]."""
        pm = self.fitter.param_model
        info = self.abcd_info
        n_outer = info["n_outer"]
        n_smooth = info["n_smooth"]
        nc = info["nc"]
        n_free_reg = info["n_free_reg"]
        n_tot_reg = info["n_tot_reg"]

        # Parameter layout in ABCD models is [n_free_reg, n_outer, nc]
        p_slice = tf.reshape(
            tf.transpose(tf.reshape(all_params, [n_free_reg, n_outer, nc]), [1, 0, 2]),
            [n_outer, n_free_reg * nc],
        )

        def _eval_slice(ps):
            if info["is_smooth"]:
                pr = tf.reshape(ps, [n_outer, n_free_reg, nc])
                vals = tf.exp(tf.einsum("mrk,ks->mrs", pr, pm.basis))
            else:
                vals = tf.square(tf.reshape(ps, [n_outer, n_free_reg, 1]))
            if info["is_ext"]:
                a, b, c, ax, bx = (
                    vals[:, 0],
                    vals[:, 1],
                    vals[:, 2],
                    vals[:, 3],
                    vals[:, 4],
                )
                a_safe = tf.where(a == 0.0, tf.ones_like(a) * 1e-10, a)
                bx_safe = tf.where(bx == 0.0, tf.ones_like(bx) * 1e-10, bx)
                d = c * ax * b**2 / (bx_safe * a_safe**2)
                if pm.yield_correction:
                    d = d * tf.reshape(pm.mc_factor_D, [n_outer, n_smooth])
                stacked = tf.stack([a, b, c, d, ax, bx], axis=1)
            else:
                a, b, c = vals[:, 0], vals[:, 1], vals[:, 2]
                b_safe = tf.where(b == 0.0, tf.ones_like(b) * 1e-10, b)
                d = a * c / b_safe
                if pm.yield_correction:
                    d = d * tf.reshape(pm.mc_factor_D, [n_outer, n_smooth])
                stacked = tf.stack([a, b, c, d], axis=1)
            return tf.reshape(stacked, [n_outer, n_tot_reg * n_smooth])

        with tf.GradientTape() as t2:
            t2.watch(p_slice)
            with tf.GradientTape(persistent=True) as t1:
                t1.watch(p_slice)
                r_m = _eval_slice(p_slice)
                scalar_2nd = tf.reduce_sum(gy_m * r_m)
            J_r = t1.batch_jacobian(r_m, p_slice)
            g_2nd = t1.gradient(scalar_2nd, p_slice)
        H_2nd_m = t2.batch_jacobian(g_2nd, p_slice)
        del t1, t2
        return J_r, H_2nd_m

    def _assemble_abcd_blocks(self, H_aa_m, H_as_m):
        """Map per-slice H_aa_m [n_outer, D, D] and H_as_m [n_outer, D, nsyst]
        back to parameter order [n_free_reg, n_outer, nc] with zero scatter."""
        info = self.abcd_info
        n_outer = info["n_outer"]
        n_free_reg = info["n_free_reg"]
        nc = info["nc"]
        nmodel = n_free_reg * n_outer * nc
        dtype = H_aa_m.dtype

        if n_outer <= 512:
            # Pure GPU block-diagonal assembly without scatter (29 MB at nmodel=1920)
            eye_m = tf.eye(n_outer, dtype=dtype)
            H_aa_blk = tf.einsum("mij,mn->minj", H_aa_m, eye_m)
            H_aa_6d = tf.reshape(
                H_aa_blk, [n_outer, n_free_reg, nc, n_outer, n_free_reg, nc]
            )
            H_aa = tf.reshape(
                tf.transpose(H_aa_6d, [1, 0, 2, 4, 3, 5]), [nmodel, nmodel]
            )
        else:
            # Very large n_outer (unsmoothed ABCD): build block-diagonal operator
            H_aa_blk = tf.linalg.LinearOperatorBlockDiag(
                [tf.linalg.LinearOperatorFullMatrix(H_aa_m[m]) for m in range(n_outer)]
            ).to_dense()
            H_aa_6d = tf.reshape(
                H_aa_blk, [n_outer, n_free_reg, nc, n_outer, n_free_reg, nc]
            )
            H_aa = tf.reshape(
                tf.transpose(H_aa_6d, [1, 0, 2, 4, 3, 5]), [nmodel, nmodel]
            )

        if H_as_m is None:
            return H_aa, None
        nsyst = tf.shape(H_as_m)[-1]
        H_as = tf.reshape(
            tf.transpose(
                tf.reshape(H_as_m, [n_outer, n_free_reg, nc, nsyst]), [1, 0, 2, 3]
            ),
            [nmodel, nsyst],
        )
        return H_aa, H_as

    def _effective_proc_logk(self, logk_p, d1_asym):
        """Return effective slope E_p [nbins, nsyst] for process p."""
        if d1_asym is None:
            return logk_p  # [nbins, nsyst]
        # Asymmetric: logk_p is [nbins, 2, nsyst]
        return logk_p[:, 0, :] + logk_p[:, 1, :] * d1_asym[None, :]

    def _single_term_hessian(
        self,
        all_params,
        rnorm_full,
        theta,
        mthetaalpha,
        d1_asym,
        d2_asym,
        norm_bp,
        logk_term,
        profile,
        *,
        fixed_beta=None,
        add_ubeta=True,
        replica=None,
        second_order_weights=None,
        stat_only_nstat=None,
        comp_weight=0.0,
        comp_meat=False,
        return_parts=False,
        use_row_filter=False,
        gauss_newton=False,
    ):
        """Exact Hessian contribution of a single (norm_bp, logk_term) likelihood term.

        ``replica``: optional ``(_ReplicaExponents, r)`` when this term is a
        leave-one-out replica with bounded split logk; ``logk_term`` is then the
        full logk, used for the processes without fold differences. The second
        derivatives of its deviations, which couple the replicas, are not
        included: the factors [nbins, nproc] they multiply are appended to the
        list ``second_order_weights``.
        ``stat_only_nstat``: if not None, compute only the leading
        ``[nstat, nstat]`` submatrix (used by ``impacts_parms`` for ``hess_no_bbb``).
        ``gauss_newton``: if True, drop second-order residual terms and clamp the
        per-bin curvature matrix to be positive semidefinite so the likelihood
        (and Gaussian-prior) curvature is guaranteed PSD; parameter-only
        regularizer Hessians are added unchanged (PSD for convex regularizers).
        """
        fitter = self.fitter
        nbins = fitter.indata.nbins
        nproc = fitter.indata.nproc
        nsyst = fitter.indata.nsyst
        nmodel = fitter.param_model.nparams
        dtype = fitter.indata.dtype
        log_normal = fitter.indata.systematic_type == "log_normal"
        sym = fitter.indata.symmetric_tensor

        # Forward yields for this term
        if replica is not None:
            exponents, r_idx = replica
            logsnorm = exponents.logsnorm[r_idx]
        else:
            exponents = r_idx = None
            mlogk = tf.reshape(logk_term, [nbins * nproc, -1])
            logsnorm = tf.reshape(tf.matmul(mlogk, mthetaalpha), [nbins, nproc])

        if log_normal:
            y_bp = norm_bp * tf.exp(logsnorm)
            mu_bp = rnorm_full * y_bp
        else:
            y_bp = norm_bp
            scaled_logsnorm = (
                logsnorm * fitter.rnorm_init[:nbins]
                if fitter.rnorm_init is not None
                else logsnorm
            )
            mu_bp = norm_bp * rnorm_full + scaled_logsnorm

        # Per-bin 1st & 2nd derivatives of (ln + lbeta [+ comp]) w.r.t. (mu_v, mu_c)
        g_v, g_c, w_vv, w_vc, w_cc, zv_mask = self._bin_derivs(
            mu_bp,
            profile=profile,
            fixed_beta=fixed_beta,
            add_ubeta=add_ubeta,
            comp_weight=comp_weight,
            comp_meat=comp_meat,
        )
        has_zv = zv_mask is not None
        g_bp = (
            tf.where(zv_mask, g_c[:, None], g_v[:, None])
            if has_zv
            else tf.broadcast_to(g_v[:, None], [nbins, nproc])
        )
        if gauss_newton:
            # Clamp the per-bin curvature matrix to be positive semidefinite
            # (2x2 Sylvester criterion when zero-variance processes are present).
            w_vv_eff = tf.maximum(w_vv, 0.0)
            if has_zv:
                w_cc_eff = tf.maximum(w_cc, 0.0)
                max_vc = tf.sqrt(w_vv_eff * w_cc_eff)
                w_vc_eff = tf.clip_by_value(w_vc, -max_vc, max_vc)
            else:
                w_cc_eff = w_vc_eff = None
        else:
            w_vv_eff, w_vc_eff, w_cc_eff = w_vv, w_vc, w_cc

        # Determine which systematic columns we need (all, or only [:nsyst_stat] for stat_only)
        if stat_only_nstat is not None:
            nsyst_need = max(0, stat_only_nstat - nmodel)
        else:
            nsyst_need = nsyst

        # Helper to slice effective slope E_p [nbins, nsyst_need]
        def _proc_slopes(p):
            if replica is not None and self.proc_has_fold_diff[p]:
                return exponents.columns(r_idx, p, nsyst_need)
            if sym:
                lp = logk_term[:, p, :nsyst_need]
                d1_s = None
            else:
                lp = logk_term[:, p, :, :nsyst_need]
                d1_s = d1_asym[:nsyst_need]
            return self._effective_proc_logk(lp, d1_s)

        # 1. Systematic Jacobians J_v, J_c [nbins, nsyst_need] and H_ss
        # Combined into a single per-process pass so E_p is only formed once per
        # process.
        if nsyst_need > 0:
            if log_normal:
                scale_bp = mu_bp
            else:
                scale_bp = (
                    fitter.rnorm_init[:nbins]
                    if fitter.rnorm_init is not None
                    else tf.ones([nbins, nproc], dtype=dtype)
                )

            if has_zv:
                sv_bp = tf.where(zv_mask, tf.zeros_like(scale_bp), scale_bp)
                sc_bp = tf.where(zv_mask, scale_bp, tf.zeros_like(scale_bp))
            else:
                sv_bp = scale_bp
                sc_bp = None

            a_bp = g_bp * scale_bp  # [nbins, nproc]
            if second_order_weights is not None:
                second_order_weights.append(a_bp)
            H_ss = tf.zeros([nsyst_need, nsyst_need], dtype=dtype)
            J_v = tf.zeros([nbins, nsyst_need], dtype=dtype)
            J_c = tf.zeros([nbins, nsyst_need], dtype=dtype) if has_zv else None
            diag_extra = (
                tf.zeros([nsyst_need], dtype=dtype) if d2_asym is not None else None
            )
            use_fast_einsum = sym and replica is None and nsyst_need == nsyst

            # Only full-sample calls can use support from the nominal tensor.
            # Fold-specific slopes and normalizations may have wider support.
            pack = use_fast_einsum and use_row_filter and log_normal
            if use_fast_einsum:
                J_v = tf.einsum("bp,bps->bs", sv_bp, logk_term)
                J_c = tf.einsum("bp,bps->bs", sc_bp, logk_term) if has_zv else None

            if not gauss_newton or not use_fast_einsum:
                need_hss_p = log_normal and not gauss_newton
                for p in range(nproc):
                    if pack and p in self.packed_processes:
                        H_ss = packed_hessian.add_residual(
                            H_ss, self.packed_processes[p], logk_term, a_bp, p
                        )
                        continue
                    acols = self.proc_active_cols[p]
                    arows = (
                        self.proc_active_rows[p]
                        if (use_row_filter and log_normal and replica is None)
                        else None
                    )
                    if (
                        acols is not None
                        and len(acols) == 0
                        and not self.proc_has_fold_diff[p]
                    ):
                        continue
                    if arows is not None and int(arows.shape[0]) == 0:
                        continue

                    if not use_fast_einsum or need_hss_p:
                        if (
                            acols is not None
                            and not self.proc_has_fold_diff[p]
                            and nsyst_need == nsyst
                        ):
                            cols_tf = tf.constant(acols, dtype=tf.int32)
                            lp_sub = (
                                tf.gather(logk_term[:, p, :], cols_tf, axis=1)
                                if sym
                                else tf.gather(logk_term[:, p, :, :], cols_tf, axis=2)
                            )
                            d1_sub = None if sym else tf.gather(d1_asym, cols_tf)
                            E_sub = self._effective_proc_logk(
                                lp_sub, d1_sub
                            )  # [nbins, k_p]
                            if not use_fast_einsum:
                                eye_sub = tf.one_hot(
                                    cols_tf, nsyst_need, dtype=dtype
                                )  # [k_p, nsyst]
                                J_v = J_v + tf.matmul(
                                    sv_bp[:, p : p + 1] * E_sub, eye_sub
                                )
                                if has_zv:
                                    J_c = J_c + tf.matmul(
                                        sc_bp[:, p : p + 1] * E_sub, eye_sub
                                    )
                            if need_hss_p:
                                if arows is not None:
                                    E_r = tf.gather(E_sub, arows, axis=0)
                                    a_r = tf.gather(a_bp[:, p : p + 1], arows, axis=0)
                                    h_sub = tf.matmul(E_r, E_r * a_r, transpose_a=True)
                                else:
                                    h_sub = tf.matmul(
                                        E_sub,
                                        E_sub * a_bp[:, p : p + 1],
                                        transpose_a=True,
                                    )
                                idx_grid = tf.stack(
                                    tf.meshgrid(cols_tf, cols_tf, indexing="ij"),
                                    axis=-1,
                                )
                                H_ss = tf.tensor_scatter_nd_add(
                                    H_ss,
                                    tf.reshape(idx_grid, [-1, 2]),
                                    tf.reshape(h_sub, [-1]),
                                )
                        elif (
                            use_fast_einsum
                            and need_hss_p
                            and (
                                arows is not None
                                or (
                                    self.proc_col_span[p] is not None
                                    and not self.proc_has_fold_diff[p]
                                )
                            )
                        ):
                            cspan = (
                                None
                                if self.proc_has_fold_diff[p]
                                else self.proc_col_span[p]
                            )
                            if cspan is not None:
                                c_lo, c_hi = cspan
                                lk_p = logk_term[:, p, c_lo:c_hi]
                            else:
                                c_lo, c_hi = 0, nsyst_need
                                lk_p = logk_term[:, p, :nsyst_need]
                            if arows is not None:
                                E_r = tf.gather(lk_p, arows, axis=0)
                                a_r = tf.gather(a_bp[:, p : p + 1], arows, axis=0)
                            else:
                                E_r = lk_p
                                a_r = a_bp[:, p : p + 1]
                            h_s = tf.matmul(E_r, E_r * a_r, transpose_a=True)
                            del E_r, a_r
                            if cspan is not None:
                                h_s = tf.pad(
                                    h_s,
                                    [
                                        [c_lo, nsyst_need - c_hi],
                                        [c_lo, nsyst_need - c_hi],
                                    ],
                                )
                            H_ss = H_ss + h_s
                            del h_s
                        else:
                            E_p = _proc_slopes(p)
                            if not use_fast_einsum:
                                J_v = J_v + sv_bp[:, p : p + 1] * E_p
                                if has_zv and self.proc_has_zv[p]:
                                    J_c = J_c + sc_bp[:, p : p + 1] * E_p
                            if need_hss_p:
                                if arows is not None:
                                    E_r = tf.gather(E_p, arows, axis=0)
                                    a_r = tf.gather(a_bp[:, p : p + 1], arows, axis=0)
                                    H_ss = H_ss + tf.matmul(
                                        E_r, E_r * a_r, transpose_a=True
                                    )
                                    del E_r, a_r
                                else:
                                    H_ss = H_ss + tf.matmul(
                                        E_p,
                                        E_p * a_bp[:, p : p + 1],
                                        transpose_a=True,
                                    )
                            del E_p

                    if d2_asym is not None and not gauss_newton:
                        if replica is not None and self.proc_has_fold_diff[p]:
                            l1_eff = exponents.columns(
                                r_idx, p, nsyst_need, part="halfdiff"
                            )
                        else:
                            l1_eff = logk_term[:, p, 1, :nsyst_need]
                        diag_extra = diag_extra + tf.reduce_sum(
                            a_bp[:, p : p + 1] * l1_eff, axis=0
                        )

            if pack and self.packed_jacobian is not None:
                H_ss = packed_hessian.add_jacobian(
                    H_ss, self.packed_jacobian, J_v, J_c, w_vv_eff, w_vc_eff, w_cc_eff
                )
            elif has_zv:
                H_ss = (
                    H_ss
                    + tf.matmul(
                        J_v,
                        J_v * w_vv_eff[:, None] + J_c * w_vc_eff[:, None],
                        transpose_a=True,
                    )
                    + tf.matmul(
                        J_c,
                        J_v * w_vc_eff[:, None] + J_c * w_cc_eff[:, None],
                        transpose_a=True,
                    )
                )
            else:
                H_ss = H_ss + tf.matmul(J_v, J_v * w_vv_eff[:, None], transpose_a=True)

            if d2_asym is not None and not gauss_newton:
                H_ss = tf.linalg.set_diag(
                    H_ss, tf.linalg.diag_part(H_ss) + diag_extra * d2_asym[:nsyst_need]
                )
        else:
            J_v = J_c = None
            H_ss = tf.zeros([0, 0], dtype=dtype)

        # 2. ParamModel blocks H_aa and H_as (ABCD family)
        if nmodel > 0 and self.abcd_info is not None:
            info = self.abcd_info
            p_idx = info["p_idx"]
            bin_idx_m = info["bin_idx_m"]
            in_shard_mask = info.get("in_shard_mask")

            y_m = tf.gather(y_bp[:, p_idx], bin_idx_m)
            g_m = tf.gather(g_bp[:, p_idx], bin_idx_m)
            if in_shard_mask is not None:
                y_m = y_m * in_shard_mask
                g_m = g_m * in_shard_mask
            J_r, H_2nd_m = self._abcd_slice_derivs(all_params, g_m * y_m)
            J_mu_m = y_m[:, :, None] * J_r

            if has_zv:
                is_c_m = tf.cast(tf.gather(zv_mask[:, p_idx], bin_idx_m), dtype)
                is_v_m = 1.0 - is_c_m
                w_vv_m = tf.gather(w_vv_eff, bin_idx_m)
                w_vc_m = tf.gather(w_vc_eff, bin_idx_m)
                w_cc_m = tf.gather(w_cc_eff, bin_idx_m)
                w_aa_m = (
                    is_v_m * w_vv_m + 2.0 * is_v_m * is_c_m * w_vc_m + is_c_m * w_cc_m
                )
                w_av_m = is_v_m * w_vv_m + is_c_m * w_vc_m
                w_ac_m = is_v_m * w_vc_m + is_c_m * w_cc_m
            else:
                w_aa_m = tf.gather(w_vv_eff, bin_idx_m)
                w_av_m = w_aa_m
                w_ac_m = None

            H_aa_m = tf.matmul(J_mu_m, J_mu_m * w_aa_m[:, :, None], transpose_a=True)
            if not gauss_newton:
                H_aa_m = H_aa_m + H_2nd_m

            if nsyst_need > 0:
                Jv_m = tf.gather(J_v, bin_idx_m)
                rhs_m = Jv_m * w_av_m[:, :, None]
                if has_zv:
                    Jc_m = tf.gather(J_c, bin_idx_m)
                    rhs_m = rhs_m + Jc_m * w_ac_m[:, :, None]
                if log_normal and not gauss_newton:
                    E_p0 = _proc_slopes(p_idx)
                    Ep_m = tf.gather(E_p0, bin_idx_m)
                    rhs_m = rhs_m + Ep_m * g_m[:, :, None]
                H_as_m = tf.matmul(J_mu_m, rhs_m, transpose_a=True)
            else:
                H_as_m = None

            H_aa, H_as = self._assemble_abcd_blocks(H_aa_m, H_as_m)
            if return_parts:
                return H_aa, H_as, H_ss
            if nsyst_need == 0:
                return H_aa
            top = tf.concat([H_aa, H_as], axis=1)
            bot = tf.concat([tf.transpose(H_as), H_ss], axis=1)
            return tf.concat([top, bot], axis=0)

        if return_parts:
            return None, None, H_ss
        return H_ss

    def shard_hessian_parts(
        self, profile=True, stat_only_nstat=None, gauss_newton=False
    ):
        """Compute local (H_aa, H_as, H_ss) for a single bin shard (no prior/reg)."""
        fitter = self.fitter
        nbins = fitter.indata.nbins
        if nbins == 0:
            return None, None, None
        nproc = fitter.indata.nproc
        dtype = fitter.indata.dtype

        poi = fitter.get_poi()
        model_nui = fitter.get_model_nui()
        theta = fitter.get_theta()
        all_params = tf.concat([poi, model_nui], axis=0)
        if self._param_compute_fn is None:
            rnorm_full = tf.ones([nbins, nproc], dtype=dtype)
        else:
            rnorm = self._param_compute_fn(all_params)
            if rnorm.shape[0] == 1 or rnorm.shape[1] == 1:
                rnorm_full = tf.broadcast_to(rnorm, [nbins, nproc])
            else:
                rnorm_full = rnorm

        mthetaalpha, d1_asym, d2_asym = self._mthetaalpha_fn(theta)
        logk_full = fitter.logk[:nbins]
        norm_full = fitter.indata.norm[:nbins]
        return self._single_term_hessian(
            all_params,
            rnorm_full,
            theta,
            mthetaalpha,
            d1_asym,
            d2_asym,
            norm_full,
            logk_full,
            profile=bool(profile),
            stat_only_nstat=stat_only_nstat,
            return_parts=True,
            use_row_filter=True,
            gauss_newton=bool(gauss_newton),
        )

    def _replica_exponents(self, logk_full, mthetaalpha, d1_asym):
        """The bounded exponents of the replicas, None without bounded split
        logk"""
        fitter = self.fitter
        if (
            fitter.logk_folds is None
            or fitter.indata.systematic_type != "log_normal"
            or fitter.mcstat_fold_bound <= 0.0
        ):
            return None
        return _ReplicaExponents(self, logk_full, mthetaalpha, d1_asym)

    def _compute_hessian_impl(
        self, profile, stat_only_nstat=None, meat=False, gauss_newton=False
    ):
        """Full objective Hessian (ordinary, k-fold jackknife, meat, or Gauss-Newton)."""
        fitter = self.fitter
        nbins = fitter.indata.nbins
        nproc = fitter.indata.nproc
        dtype = fitter.indata.dtype

        poi = fitter.get_poi()
        model_nui = fitter.get_model_nui()
        theta = fitter.get_theta()
        all_params = tf.concat([poi, model_nui], axis=0)
        rnorm = self._param_compute_fn(all_params)
        if rnorm.shape[0] == 1 or rnorm.shape[1] == 1:
            rnorm_full = tf.broadcast_to(rnorm, [nbins, nproc])
        else:
            rnorm_full = rnorm

        mthetaalpha, d1_asym, d2_asym = self._mthetaalpha_fn(theta)
        logk_full = fitter.logk[:nbins]
        norm_full = fitter.indata.norm[:nbins]

        if meat or gauss_newton or not fitter._fold_debias_active():
            comp_w = 1.0 if (meat and fitter.mcstat_bb_vref is not None) else 0.0
            H = self._single_term_hessian(
                all_params,
                rnorm_full,
                theta,
                mthetaalpha,
                d1_asym,
                d2_asym,
                norm_full,
                logk_full,
                profile=profile,
                stat_only_nstat=stat_only_nstat,
                comp_weight=comp_w,
                comp_meat=meat,
                use_row_filter=True,
                gauss_newton=bool(gauss_newton),
            )
        else:
            w_full, w_loo = fitter.jackknife_weights
            # The bin-by-bin stat compensator enters once (weight 1.0) in the
            # objective, so attach weight 1.0 / w_full to the full term before
            # multiplying H_full by w_full.
            comp_w = (1.0 / w_full) if fitter.mcstat_bb_vref is not None else 0.0
            H_full = self._single_term_hessian(
                all_params,
                rnorm_full,
                theta,
                mthetaalpha,
                d1_asym,
                d2_asym,
                norm_full,
                logk_full,
                profile=profile,
                stat_only_nstat=stat_only_nstat,
                comp_weight=comp_w,
                comp_meat=False,
            )
            H = tf.constant(w_full, dtype) * H_full
            del H_full

            split = fitter.logk_folds is not None
            k = fitter.n_folds
            exponents = self._replica_exponents(logk_full, mthetaalpha, d1_asym)
            weights = [] if exponents is not None else None
            for r in range(k):
                lk_r = logk_full
                if split and exponents is None:
                    lk_r = fitter.logk_folds[r, :nbins]
                    if fitter.indata.systematic_type == "normal":
                        # rescaled like the replica's nominal
                        lk_r = tf.constant(k / (k - 1.0), dtype) * lk_r
                H_r = self._single_term_hessian(
                    all_params,
                    rnorm_full,
                    theta,
                    mthetaalpha,
                    d1_asym,
                    d2_asym,
                    fitter.norm_replicas[r, :nbins],
                    lk_r,
                    profile=profile,
                    fixed_beta=None if profile else fitter.mcstat_replica_beta[r],
                    add_ubeta=False,
                    replica=None if exponents is None else (exponents, r),
                    second_order_weights=weights,
                    stat_only_nstat=stat_only_nstat,
                )
                H = H - tf.constant(w_loo, dtype) * H_r
                del H_r, lk_r
            if weights:
                # second derivatives of the bounded deviations, over all replicas
                nmodel = fitter.param_model.nparams
                nsyst_need = int(H.shape[0]) - nmodel
                H_2nd = tf.zeros([nsyst_need, nsyst_need], dtype=dtype)
                for p in range(nproc):
                    if self.proc_has_fold_diff[p]:
                        H_2nd = H_2nd + exponents.second_order(
                            p,
                            nsyst_need,
                            [tf.constant(-w_loo, dtype) * a[:, p] for a in weights],
                        )
                H = H + tf.pad(H_2nd, [[nmodel, 0], [nmodel, 0]])

        # Add prior curvature cw and parameter-only regularizer Hessians
        n_out = int(H.shape[0])
        cw = fitter.cw[:n_out]
        H = tf.linalg.set_diag(H, tf.linalg.diag_part(H) + cw)
        H = _add_regularizer_hessians(fitter, H, n_out)

        if len(fitter.frozen_params) > 0:
            fmask = tf.cast(~fitter.frozen_params_mask[:n_out], dtype)
            H = H * fmask[:, None] * fmask[None, :]
        return H

    def can_handle_current_state(self):
        fitter = self.fitter
        if not can_use_direct_hessian(fitter):
            return False
        if (
            fitter._fold_debias_active()
            and fitter.logk_folds is not None
            and fitter.n_folds > 2
            and fitter.indata.systematic_type == "log_normal"
            and fitter.mcstat_fold_bound > 0.0
            and fitter.mcstat_fold_bound_form != "taper"
        ):
            return False
        return True

    def hessian(self, profile=True, gauss_newton=False):
        return self._compute_hessian_impl(
            profile=bool(profile), gauss_newton=bool(gauss_newton)
        )

    def hessian_stat_block(self, nstat, profile=False):
        return self._compute_hessian_impl(
            profile=bool(profile), stat_only_nstat=int(nstat)
        )

    def _compute_fisher_impl(self, debiased):
        """Direct Gauss-Newton Fisher curvature F = F_data + diag(cw) (GPU-resident)."""
        fitter = self.fitter
        nbins = fitter.indata.nbins
        nproc = fitter.indata.nproc
        nsyst = fitter.indata.nsyst
        nmodel = fitter.param_model.nparams
        dtype = fitter.indata.dtype
        log_normal = fitter.indata.systematic_type == "log_normal"
        sym = fitter.indata.symmetric_tensor

        poi = fitter.get_poi()
        model_nui = fitter.get_model_nui()
        theta = fitter.get_theta()
        all_params = tf.concat([poi, model_nui], axis=0)
        rnorm = self._param_compute_fn(all_params)
        if rnorm.shape[0] == 1 or rnorm.shape[1] == 1:
            rnorm_full = tf.broadcast_to(rnorm, [nbins, nproc])
        else:
            rnorm_full = rnorm

        mthetaalpha, d1_asym, _ = self._mthetaalpha_fn(theta)
        logk_full = fitter.logk[:nbins]

        # Reference prediction nref and diagonal Fisher weight D = 1 / (var + var_bb)
        def _yields_bp(norm_bp, logk_t, replica=None, add_scale=1.0):
            if replica is not None:
                ls = replica[0].logsnorm[replica[1]]
            else:
                ml = tf.reshape(logk_t, [nbins * nproc, -1])
                ls = tf.reshape(tf.matmul(ml, mthetaalpha), [nbins, nproc])
            if log_normal:
                y = norm_bp * tf.exp(ls)
                mu = rnorm_full * y
            else:
                y = norm_bp
                scaled = (
                    ls * fitter.rnorm_init[:nbins]
                    if fitter.rnorm_init is not None
                    else ls
                )
                mu = norm_bp * rnorm_full + tf.constant(add_scale, dtype) * scaled
            return y, mu

        J_r_cached = None
        if nmodel > 0:
            info = self.abcd_info
            bin_idx_m = info["bin_idx_m"]
            zeros_m = tf.zeros(tf.shape(bin_idx_m), dtype=dtype)
            J_r_cached, _ = self._abcd_slice_derivs(all_params, zeros_m)

        def _jacobians(y_bp, mu_bp, logk_t, replica=None, add_scale=1.0):
            # Systematic Jacobian J_s [nbins, nsyst]
            if log_normal:
                scale_bp = mu_bp
            else:
                base_s = (
                    fitter.rnorm_init[:nbins]
                    if fitter.rnorm_init is not None
                    else tf.ones([nbins, nproc], dtype=dtype)
                )
                scale_bp = tf.constant(add_scale, dtype) * base_s

            if sym and replica is None:
                J_s = tf.einsum("bp,bps->bs", scale_bp, logk_t)
            else:
                J_s = tf.zeros([nbins, nsyst], dtype=dtype)
                for p in range(nproc):
                    acols = self.proc_active_cols[p]
                    if (
                        acols is not None
                        and len(acols) == 0
                        and not self.proc_has_fold_diff[p]
                    ):
                        continue
                    if replica is not None and self.proc_has_fold_diff[p]:
                        E_p = replica[0].columns(replica[1], p, nsyst)
                    else:
                        lp = logk_t[:, p, :] if sym else logk_t[:, p, :, :]
                        E_p = self._effective_proc_logk(lp, d1_asym)
                    J_s = J_s + scale_bp[:, p : p + 1] * E_p

            if nmodel > 0:
                info = self.abcd_info
                p_idx = info["p_idx"]
                bin_idx_m = info["bin_idx_m"]
                y_m = tf.gather(y_bp[:, p_idx], bin_idx_m)
                J_mu_m = y_m[:, :, None] * J_r_cached
            else:
                J_mu_m = None
            return J_s, J_mu_m

        def _jt_d_j(J_s, J_mu_m, D):
            H_ss = tf.matmul(J_s, J_s * D[:, None], transpose_a=True)
            if nmodel == 0:
                return H_ss
            bin_idx_m = self.abcd_info["bin_idx_m"]
            D_m = tf.gather(D, bin_idx_m)
            H_aa_m = tf.matmul(J_mu_m, J_mu_m * D_m[:, :, None], transpose_a=True)
            Js_m = tf.gather(J_s, bin_idx_m)
            H_as_m = tf.matmul(J_mu_m, Js_m * D_m[:, :, None], transpose_a=True)
            H_aa, H_as = self._assemble_abcd_blocks(H_aa_m, H_as_m)
            top = tf.concat([H_aa, H_as], axis=1)
            bot = tf.concat([tf.transpose(H_as), H_ss], axis=1)
            return tf.concat([top, bot], axis=0)

        var_bb = fitter._bb_model_variance()
        if not fitter._fold_debias_active():
            y_bp, mu_bp = _yields_bp(fitter.indata.norm[:nbins], logk_full)
            nref = tf.reduce_sum(mu_bp, axis=-1)
            var = fitter.varnobs if fitter.chisqFit else nref
            if var_bb is not None:
                var = var + var_bb
            D = tf.math.divide_no_nan(tf.ones_like(nref), var)
            J_s, J_mu_m = _jacobians(y_bp, mu_bp, logk_full)
            F = _jt_d_j(J_s, J_mu_m, D)
        else:
            # Gauss-Newton form of the jackknife (Fitter._fisher_data_terms): the
            # leave-one-out predictions and their mean
            k = fitter.n_folds
            split = fitter.logk_folds is not None
            exponents = self._replica_exponents(logk_full, mthetaalpha, d1_asym)
            add_s = k / (k - 1.0) if split else 1.0
            rep_J_s = []
            rep_J_m = []
            n_mean = tf.zeros([nbins], dtype=dtype)
            for r in range(k):
                rep = None if exponents is None else (exponents, r)
                lk_r = (
                    fitter.logk_folds[r, :nbins] if split and rep is None else logk_full
                )
                y_r, mu_r = _yields_bp(
                    fitter.norm_replicas[r, :nbins], lk_r, replica=rep, add_scale=add_s
                )
                n_mean = n_mean + tf.reduce_sum(mu_r, axis=-1) / k
                js_r, jm_r = _jacobians(y_r, mu_r, lk_r, replica=rep, add_scale=add_s)
                rep_J_s.append(js_r)
                if nmodel > 0:
                    rep_J_m.append(jm_r)

            var = fitter.varnobs if fitter.chisqFit else n_mean
            if var_bb is not None:
                var = var + var_bb
            D = tf.math.divide_no_nan(tf.ones_like(n_mean), var)

            F = _jt_d_j(
                tf.add_n(rep_J_s) / k, tf.add_n(rep_J_m) / k if nmodel > 0 else None, D
            )
            if debiased:
                w_full, w_loo = fitter.jackknife_weights
                F_self = tf.add_n(
                    [
                        _jt_d_j(rep_J_s[r], rep_J_m[r] if nmodel > 0 else None, D)
                        for r in range(k)
                    ]
                )
                F = tf.constant(w_full, dtype) * F - tf.constant(w_loo, dtype) * F_self

        # Subtract _gn_marginal_variance_term() Hessian when applicable
        # (matches Fitter._gn_shift: active for the meat / undebiased Fisher
        # whenever mcstat_bb_vref is set).
        if fitter.mcstat_bb_vref is not None and not (
            debiased and fitter._fold_debias_active()
        ):
            bb = fitter.bbstat
            ok_b = ~bb.betamask[:nbins]
            scale = tf.where(
                ok_b,
                tf.sqrt(tf.where(ok_b, bb.varbeta[:nbins], 0.0))
                / tf.where(ok_b, bb.sumw[:nbins], 1.0),
                0.0,
            )
            y_f, mu_f = _yields_bp(fitter.indata.norm[:nbins], logk_full)
            if self.has_zv:
                zv_m = bb.proc_zero_var_mask[:nbins]
                mu_v_bp = tf.where(zv_m, tf.zeros_like(mu_f), mu_f)
            else:
                zv_m = None
                mu_v_bp = mu_f
            n_active = tf.reduce_sum(mu_v_bp, axis=-1)
            u_b = scale * n_active
            var_data = (
                fitter.varnobs[:nbins]
                if fitter.chisqFit
                else tf.reduce_sum(mu_f, axis=-1)
            )
            V_b = var_data + tf.square(u_b)
            D_mv = tf.math.divide_no_nan(2.0 * tf.square(scale * u_b), tf.square(V_b))
            if log_normal:
                sv_f = mu_v_bp
            else:
                base_s = (
                    fitter.rnorm_init[:nbins]
                    if fitter.rnorm_init is not None
                    else tf.ones([nbins, nproc], dtype=dtype)
                )
                sv_f = (
                    tf.where(zv_m, tf.zeros_like(base_s), base_s)
                    if self.has_zv
                    else base_s
                )
            if sym:
                Jv_s = tf.einsum("bp,bps->bs", sv_f, logk_full)
            else:
                Jv_s = tf.zeros([nbins, nsyst], dtype=dtype)
                for p in range(nproc):
                    Jv_s = Jv_s + sv_f[:, p : p + 1] * self._effective_proc_logk(
                        logk_full[:, p, :, :], d1_asym
                    )
            if nmodel > 0:
                info = self.abcd_info
                p_idx = info["p_idx"]
                bin_idx_m = info["bin_idx_m"]
                y_m = tf.gather(y_f[:, p_idx], bin_idx_m)
                if self.has_zv:
                    is_v_m = 1.0 - tf.cast(tf.gather(zv_m[:, p_idx], bin_idx_m), dtype)
                    y_m = y_m * is_v_m
                Jv_m = y_m[:, :, None] * J_r_cached
            else:
                Jv_m = None
            F = F - _jt_d_j(Jv_s, Jv_m, D_mv)

        F = tf.linalg.set_diag(F, tf.linalg.diag_part(F) + fitter.cw)
        F = _add_regularizer_hessians(fitter, F, int(F.shape[0]))
        if len(fitter.frozen_params) > 0:
            fmask = tf.cast(~fitter.frozen_params_mask, dtype)
            F = F * fmask[:, None] * fmask[None, :]
        return F

    def can_handle_split_meat(self):
        fitter = self.fitter
        return self.can_handle_current_state() and fitter._fold_debias_active()

    def _compute_split_meat_impl(self):
        """Exact analytical split-contrast meat B_split = L C L^T + 1/2 Q C Q^T
        for any number of folds (Fitter._mcstat_split_meat_hvp_batch).

        With G_r = dL_r / dN_r the derivative of the likelihood of replica r with
        respect to its nominal template, N_r = k/(k-1) sum_{f != f_r} F_f and the
        weight (k-1)/k of the replicas in the jackknife, the derivative of the
        objective with respect to fold f is G_{r(f)} - sum_r G_r, r(f) the replica
        that lacks fold f. The sum is common to the folds, which the covariance
        C = diag(v) - v v^T / sum(v) of the folds given the full sample projects
        out: per (bin, proc) B_split is the v-weighted scatter of the k rows
        Y_r = dG_r / dx, v_r the variance of the fold that replica r lacks. That
        is k dense DGEMMs per process (one for k = 2, C being of rank 1) instead
        of 4 * npar mixed autodiff Hessian-vector products.
        """
        fitter = self.fitter
        nbins = fitter.indata.nbins
        nproc = fitter.indata.nproc
        nsyst = fitter.indata.nsyst
        nmodel = fitter.param_model.nparams
        dtype = fitter.indata.dtype
        log_normal = fitter.indata.systematic_type == "log_normal"
        sym = fitter.indata.symmetric_tensor
        split = fitter.logk_folds is not None
        k = fitter.n_folds

        poi = fitter.get_poi()
        model_nui = fitter.get_model_nui()
        theta = fitter.get_theta()
        all_params = tf.concat([poi, model_nui], axis=0)
        rnorm = self._param_compute_fn(all_params)
        if rnorm.shape[0] == 1 or rnorm.shape[1] == 1:
            rnorm_full = tf.broadcast_to(rnorm, [nbins, nproc])
        else:
            rnorm_full = rnorm

        mthetaalpha, d1_asym, _ = self._mthetaalpha_fn(theta)
        logk_full = fitter.logk[:nbins]
        exponents = self._replica_exponents(logk_full, mthetaalpha, d1_asym)
        # the split logk of an additive systematic is that of the replica's
        # (k-1)/k of the events, rescaled like its nominal
        add_scale = tf.constant(k / (k - 1.0) if split else 1.0, dtype)

        # Fold-independent scaling of each replica: s_r = d mu / d N, exp_r, add_r
        exp_reps = []
        s_reps = []
        add_reps = []
        lk_reps = []
        for r in range(k):
            if exponents is not None:
                # logk_full is read only for processes without fold differences
                lk_r, ls_r = logk_full, exponents.logsnorm[r]
            else:
                lk_r = fitter.logk_folds[r, :nbins] if split else logk_full
                ls_r = tf.reshape(
                    tf.matmul(tf.reshape(lk_r, [nbins * nproc, -1]), mthetaalpha),
                    [nbins, nproc],
                )
            lk_reps.append(lk_r)
            if log_normal:
                er = tf.exp(ls_r)
                exp_reps.append(er)
                s_reps.append(rnorm_full * er)
                add_reps.append(None)
            else:
                exp_reps.append(None)
                s_reps.append(rnorm_full)
                scaled = (
                    ls_r * fitter.rnorm_init[:nbins]
                    if fitter.rnorm_init is not None
                    else ls_r
                )
                add_reps.append(add_scale * scaled)

        def _slope(r, p):
            if exponents is not None and self.proc_has_fold_diff[p]:
                return exponents.columns(r, p, nsyst)
            lk_r = lk_reps[r]
            lp = lk_r[:, p, :] if sym else lk_r[:, p, :, :]
            return self._effective_proc_logk(lp, d1_asym)

        if nmodel > 0:
            info = self.abcd_info
            p_idx = info["p_idx"]
            bin_idx_m = info["bin_idx_m"]
            zeros_m = tf.zeros(tf.shape(bin_idx_m), dtype=dtype)
            J_r, _ = self._abcd_slice_derivs(all_params, zeros_m)
            if self.has_zv:
                zv_mask_full = fitter.bbstat.proc_zero_var_mask[:nbins]
                is_c_p0_m = tf.cast(tf.gather(zv_mask_full[:, p_idx], bin_idx_m), dtype)
                is_v_p0_m = 1.0 - is_c_p0_m
            else:
                is_c_p0_m = None
                is_v_p0_m = None
        else:
            p_idx = bin_idx_m = J_r = is_c_p0_m = is_v_p0_m = None

        def _eval_state(F_tensor):
            # Evaluate the replicas at fold templates F_tensor [k, nbins, nproc]
            N_reps = fitter._leave_one_out_templates(F_tensor)
            state = []
            for r in range(k):
                N_r = N_reps[r]
                if log_normal:
                    mu_r = N_r * s_reps[r]
                    scale_r = mu_r
                else:
                    mu_r = N_r * s_reps[r] + add_reps[r]
                    base_s = (
                        fitter.rnorm_init[:nbins]
                        if fitter.rnorm_init is not None
                        else tf.ones([nbins, nproc], dtype=dtype)
                    )
                    scale_r = add_scale * base_s
                g_v, g_c, w_vv, w_vc, w_cc, zv_m = self._bin_derivs(
                    mu_r,
                    profile=True,
                    fixed_beta=None,
                    add_ubeta=False,
                    comp_weight=0.0,
                )
                has_zv = zv_m is not None
                if has_zv:
                    sv_r = tf.where(zv_m, tf.zeros_like(scale_r), scale_r)
                    sc_r = tf.where(zv_m, scale_r, tf.zeros_like(scale_r))
                else:
                    sv_r = scale_r
                    sc_r = None

                if sym and exponents is None:
                    J_v = tf.einsum("bp,bps->bs", sv_r, lk_reps[r])
                    J_c = tf.einsum("bp,bps->bs", sc_r, lk_reps[r]) if has_zv else None
                else:
                    J_v = tf.zeros([nbins, nsyst], dtype=dtype)
                    J_c = tf.zeros([nbins, nsyst], dtype=dtype) if has_zv else None
                    for p in range(nproc):
                        acols = self.proc_active_cols[p]
                        if (
                            acols is not None
                            and len(acols) == 0
                            and not self.proc_has_fold_diff[p]
                        ):
                            continue
                        E_rp = _slope(r, p)
                        J_v = J_v + sv_r[:, p : p + 1] * E_rp
                        if has_zv and self.proc_has_zv[p]:
                            J_c = J_c + sc_r[:, p : p + 1] * E_rp
                        del E_rp

                if nmodel > 0:
                    y_p0 = N_r[:, p_idx]
                    if log_normal:
                        y_p0 = y_p0 * exp_reps[r][:, p_idx]
                    J_mu_m = tf.gather(y_p0, bin_idx_m)[:, :, None] * J_r
                else:
                    J_mu_m = None
                state.append((g_v, g_c, w_vv, w_vc, w_cc, zv_m, J_v, J_c, J_mu_m))
            return state

        F0 = fitter.indata.norm_folds[:, :nbins]
        state_z = _eval_state(F0)
        # at the mean split the replicas differ only through the split logk
        state_0 = None
        if split:
            Fmean = tf.broadcast_to(
                tf.reduce_mean(F0, axis=0, keepdims=True), tf.shape(F0)
            )
            state_0 = _eval_state(Fmean)

        # variance of the fold that each replica lacks (common.leave_one_out_weights)
        v_reps = tf.reverse(fitter.indata.sumw2_folds[:, :nbins], axis=[0])
        v_sum = tf.reduce_sum(v_reps, axis=0)

        B_ss = tf.zeros([nsyst, nsyst], dtype=dtype)
        if nmodel > 0:
            D = self.abcd_info["n_free_reg"] * self.abcd_info["nc"]
            n_outer = self.abcd_info["n_outer"]
            B_aa_m = tf.zeros([n_outer, D, D], dtype=dtype)
            B_as_m = tf.zeros([n_outer, D, nsyst], dtype=dtype)
        else:
            B_aa_m = B_as_m = None

        def _rows_for_proc(state, p, slopes):
            """Y_r = d^2 L_r / dx dN_rp of each replica: systematics [nbins,
            nsyst] and ABCD parameters"""
            xs = []
            xa = []
            for r in range(k):
                g_v, g_c, w_vv, w_vc, w_cc, zv_m, J_v, J_c, J_mu_m = state[r]
                s_rp = s_reps[r][:, p]
                if zv_m is not None:
                    is_c = tf.cast(zv_m[:, p], dtype)
                    is_v = 1.0 - is_c
                    g_rp = is_v * g_v + is_c * g_c
                    w_pv = is_v * w_vv + is_c * w_vc
                    w_pc = is_v * w_vc + is_c * w_cc
                    xs_r = (s_rp * w_pv)[:, None] * J_v + (s_rp * w_pc)[:, None] * J_c
                else:
                    g_rp = g_v
                    w_pv = w_vv
                    w_pc = None
                    xs_r = (s_rp * w_pv)[:, None] * J_v
                if log_normal:
                    xs_r = xs_r + (g_rp * s_rp)[:, None] * slopes[r]
                xs.append(xs_r)

                if nmodel > 0:
                    s_rp_m = tf.gather(s_rp, bin_idx_m)
                    w_pv_m = tf.gather(w_pv, bin_idx_m)
                    if zv_m is not None:
                        w_pc_m = tf.gather(w_pc, bin_idx_m)
                        w_pa_m = w_pv_m * is_v_p0_m + w_pc_m * is_c_p0_m
                    else:
                        w_pa_m = w_pv_m
                    xa_r = (s_rp_m * w_pa_m)[:, :, None] * J_mu_m
                    if p == p_idx:
                        g_rp_m = tf.gather(g_rp, bin_idx_m)
                        if log_normal:
                            g_rp_m = g_rp_m * tf.gather(
                                exp_reps[r][:, p_idx], bin_idx_m
                            )
                        xa_r = xa_r + g_rp_m[:, :, None] * J_r
                    xa.append(xa_r)
            return xs, xa

        def _contrasts(xs, xa, p):
            """[(d_s, d_a, weight [nbins])] whose weighted squares add up to the
            scatter of the rows of process p"""
            v = v_reps[:, :, p]
            V = v_sum[:, p]
            d_s = [xs[r] - xs[0] for r in range(1, k)]
            d_a = [xa[r] - xa[0] for r in range(1, k)] if nmodel > 0 else None
            if k == 2:
                c = tf.math.divide_no_nan(v[0] * v[1], V)
                return [(d_s[0], d_a[0] if nmodel > 0 else None, c)]
            out = [
                (d_s[r - 1], d_a[r - 1] if nmodel > 0 else None, v[r])
                for r in range(1, k)
            ]
            m_s = tf.add_n([v[r][:, None] * d_s[r - 1] for r in range(1, k)])
            m_a = None
            if nmodel > 0:
                m_a = tf.add_n(
                    [
                        tf.gather(v[r], bin_idx_m)[:, :, None] * d_a[r - 1]
                        for r in range(1, k)
                    ]
                )
            out.append((m_s, m_a, -tf.math.divide_no_nan(tf.ones_like(V), V)))
            return out

        def _accumulate(B, xs, xa, p, factor):
            B_ss, B_aa_m, B_as_m = B
            for d_s, d_a, w in _contrasts(xs, xa, p):
                w = tf.constant(factor, dtype) * w
                B_ss = B_ss + tf.matmul(d_s, d_s * w[:, None], transpose_a=True)
                if nmodel > 0:
                    w_m = tf.gather(w, bin_idx_m)[:, :, None]
                    d_sm = tf.gather(d_s, bin_idx_m)
                    B_aa_m = B_aa_m + tf.matmul(d_a, d_a * w_m, transpose_a=True)
                    B_as_m = B_as_m + tf.matmul(d_a, d_sm * w_m, transpose_a=True)
            return B_ss, B_aa_m, B_as_m

        B = (B_ss, B_aa_m, B_as_m)
        for p in range(nproc):
            if not self.proc_has_split_var[p]:
                continue
            slopes = None
            if log_normal:
                slopes = (
                    [_slope(r, p) for r in range(k)] if split else [_slope(0, p)] * k
                )
            xs, xa = _rows_for_proc(state_z, p, slopes)
            if split:
                xs0, xa0 = _rows_for_proc(state_0, p, slopes)
                B = _accumulate(B, xs0, xa0, p, 1.0)
                xs = [a - b for a, b in zip(xs, xs0)]
                xa = [a - b for a, b in zip(xa, xa0)]
                del xs0, xa0
            B = _accumulate(B, xs, xa, p, 0.5)
            del xs, xa, slopes
        B_ss, B_aa_m, B_as_m = B

        del state_z, state_0

        if nmodel > 0:
            B_aa, B_as = self._assemble_abcd_blocks(B_aa_m, B_as_m)
            top = tf.concat([B_aa, B_as], axis=1)
            bot = tf.concat([tf.transpose(B_as), B_ss], axis=1)
            B = tf.concat([top, bot], axis=0)
        else:
            B = B_ss

        if len(fitter.frozen_params) > 0:
            fmask = tf.cast(~fitter.frozen_params_mask, dtype)
            B = B * fmask[:, None] * fmask[None, :]
        return tf.constant(0.5, dtype) * (B + tf.transpose(B))

    def split_meat(self):
        return self._compute_split_meat_impl()

    def hessian_meat(self):
        return self._compute_hessian_impl(profile=True, meat=True)

    def fisher(self, debiased=True):
        return self._compute_fisher_impl(debiased=bool(debiased))


class ShardedDirectHessianBuilder:
    """Multi-device parallel orchestrator over per-shard DirectHessianBuilders.

    Because the binned NLL is additive across bin shards, the exact Hessian is

        H = sum_s H_shard_s + diag(cw) + exp(2 * tau) * sum_r H_reg_r.

    Each shard builds its own ``DirectHessianBuilder`` resident on its device
    and runs concurrently via a thread pool (TensorFlow releases the GIL during
    CUDA kernel dispatch), returning only the blocks it touches (shards with no
    ABCD bins skip ``H_aa`` and ``H_as`` entirely and return only ``H_ss``).
    The reduced dense Hessian lives on ``shards[0].device``, directly feeding
    ``tf-trust-exact`` or postfit covariance inversion.
    """

    def __init__(self, fitter):
        self.fitter = fitter
        self.shard_builders = []
        for shard in fitter.shards:
            with tf.device(shard.device):
                self.shard_builders.append(
                    DirectHessianBuilder(
                        shard,
                        bin_offset=shard.indata.start,
                        parent=fitter,
                    )
                )

    def can_handle_current_state(self):
        return can_use_direct_hessian(self.fitter)

    def _read_aux(self):
        from rabbit.sharding import _BLINDING_OFFSET_ATTRS

        fitter = self.fitter
        aux = [tf.identity(fitter.frozen_params_mask)]
        if fitter.do_blinding:
            aux.extend(
                tf.identity(getattr(fitter.blinding, name))
                for name in _BLINDING_OFFSET_ATTRS
            )
        return tuple(aux)

    def _compute_hessian(self, profile=True, stat_only_nstat=None, gauss_newton=False):
        from rabbit.sharding import _BLINDING_OFFSET_ATTRS

        fitter = self.fitter
        dtype = fitter.indata.dtype
        nmodel = fitter.param_model.nparams
        npar = int(fitter.x.shape[0])
        n_out = npar if stat_only_nstat is None else int(stat_only_nstat)
        nsyst_need = max(0, n_out - nmodel)

        x0 = tf.identity(fitter.x)
        aux = self._read_aux()
        if not profile and fitter.bbstat.enabled:
            fitter._sync_shard_bbstat()

        def _run_shard(shard, builder):
            with tf.device(shard.device):
                shard.x = tf.identity(x0)
                shard.frozen_params_mask = tf.identity(aux[0])
                if shard.do_blinding:
                    for k, name in enumerate(_BLINDING_OFFSET_ATTRS, start=1):
                        setattr(shard.blinding, name, tf.identity(aux[k]))
                return builder.shard_hessian_parts(
                    profile=profile,
                    stat_only_nstat=stat_only_nstat,
                    gauss_newton=gauss_newton,
                )

        n_shards = len(fitter.shards)
        if n_shards > 1:
            with ThreadPoolExecutor(max_workers=n_shards) as pool:
                futures = [
                    pool.submit(_run_shard, shard, builder)
                    for shard, builder in zip(fitter.shards, self.shard_builders)
                ]
                results = [f.result() for f in futures]
        else:
            results = [_run_shard(fitter.shards[0], self.shard_builders[0])]

        target_dev = fitter.shards[0].device
        with tf.device(target_dev):
            aa_parts = [tf.identity(r[0]) for r in results if r[0] is not None]
            as_parts = [tf.identity(r[1]) for r in results if r[1] is not None]
            ss_parts = [tf.identity(r[2]) for r in results if r[2] is not None]

            if nsyst_need > 0:
                if ss_parts:
                    H_ss = ss_parts[0] if len(ss_parts) == 1 else tf.add_n(ss_parts)
                else:
                    H_ss = tf.zeros([nsyst_need, nsyst_need], dtype=dtype)
            else:
                H_ss = tf.zeros([0, 0], dtype=dtype)

            if nmodel > 0:
                if aa_parts:
                    H_aa = aa_parts[0] if len(aa_parts) == 1 else tf.add_n(aa_parts)
                else:
                    H_aa = tf.zeros([nmodel, nmodel], dtype=dtype)
                if nsyst_need == 0:
                    H = H_aa
                else:
                    if as_parts:
                        H_as = as_parts[0] if len(as_parts) == 1 else tf.add_n(as_parts)
                    else:
                        H_as = tf.zeros([nmodel, nsyst_need], dtype=dtype)
                    top = tf.concat([H_aa, H_as], axis=1)
                    bot = tf.concat([tf.transpose(H_as), H_ss], axis=1)
                    H = tf.concat([top, bot], axis=0)
            else:
                H = H_ss

            if int(H.shape[0]) > n_out:
                H = H[:n_out, :n_out]

            cw = tf.identity(fitter.cw[:n_out])
            H = tf.linalg.set_diag(H, tf.linalg.diag_part(H) + cw)
            H = _add_regularizer_hessians(fitter, H, n_out)

            if len(fitter.frozen_params) > 0:
                fmask = tf.cast(~tf.identity(fitter.frozen_params_mask[:n_out]), dtype)
                H = H * fmask[:, None] * fmask[None, :]
            return H

    def hessian(self, profile=True, gauss_newton=False):
        return self._compute_hessian(
            profile=bool(profile), gauss_newton=bool(gauss_newton)
        )

    def hessian_stat_block(self, nstat, profile=False):
        return self._compute_hessian(profile=bool(profile), stat_only_nstat=int(nstat))
