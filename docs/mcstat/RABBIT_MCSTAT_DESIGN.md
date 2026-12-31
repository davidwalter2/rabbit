# Implementing MC-stat de-biasing in `rabbit`: continuous-M and the k-fold jackknife

Interfaces for the cross-fit (k-fold jackknife) / continuous-M de-biasing (see `RESULTS.md`
§3,§5–§8) inside `wmass/rabbit`. Goal: de-biased POI central value **and** a
covering covariance, with autograd-friendly objectives that fit rabbit's existing
TF-NLL + SciPy design and its matrix-free HVP.

This started as the design proposal; it has been updated to describe what is
implemented (`rabbit/fitter.py`, `rabbit/tensorwriter.py`, `rabbit/inputdata.py`,
`bin/rabbit_fit.py`). The validation history is in `RESULTS.md` §9; the checks are
`tests/test_mcstat_*.py` (shared toys in `tests/mcstat_helpers.py`).

## 0. How rabbit maps onto the math

| math (RESULTS.md) | rabbit object |
|---|---|
| per-bin prediction `n_b(θ)` | `nexp = _compute_yields_noBBB()[0]` (= `Σ_proc rnorm·exp(θ·logk)·norm`) |
| per-(bin,proc) template `M_{ib}` | `indata.sumw` / `indata.norm` |
| noise-floor moment `Q_{i,b}=Σ_e w_e² s_i s_j` (diagonal) | `indata.sumw2` [nbins, nproc] — **already stored** |
| per-bin NLL `ℓ_b(n)` | `_compute_ln(nexp)` (chisq / covariance / Poisson) |
| BB-lite σ_MC (β nuisances) | `BinByBinStat` (`bbstat`) |
| Fisher / curvature | TF autograd Hessian of `_compute_nll`; matrix-free HVP `loss_val_grad_hessp` |
| de-biased objective | extra term(s) in `_compute_nll_components` |
| final covariance | post-fit, in `cov` / `_cov_stat_floating` |

rabbit minimizes a single scalar `_compute_nll()` and gets grad/Hessian/HVP by
autodiff — exactly the "single autograd scalar" setting. So both methods inject
at the **objective** level and let autodiff produce the de-biased gradient/Hessian.

Fit options (in `Fitter.__init__` / CLI), **three orthogonal axes**:
```
--mcStatDebias {none, continuousM, kfold}            # de-bias the point/curvature; default none
--mcStatDebiasCov {curvature, sandwich, dataPropagated}  # default sandwich; dataPropagated: continuousM only
--covMode {observed, fisher}                         # curvature primitive; applies EVERYWHERE
```
`kfold` is the cross-fit method for any number of folds: `k` is inferred from the
fold axis of the input (§2a), so there is no fold-count option. The objective is
the delete-one jackknife (§2b): one likelihood with all the simulated events and
`k` with one fold left out each. `k = 2` is the two-half jackknife. (An earlier
`twoHalf` value was the same method and is removed.)
`--covMode` is orthogonal and applies uniformly to **all** curvatures — the
standard inverse-Hessian covariance *and* both the bread and meat of the de-biased
sandwich. `observed` = the autograd Hessian `∇²L` (data-conditional; Efron–Hinkley);
`fisher` = the Gauss–Newton/expected information `JᵀD J` (`J=∂n/∂θ` JVP, `D=diag(ℓ'')`;
lower-variance, cheaper, finite-MC-cleaner). Use the same mode for both factors in the sandwich.
The identity `H−A=M` for a fixed curvature penalty applies to continuous-M.
For the fold estimator, §2c gives the contributions to each factor.
Compose with existing `--binByBinStat*` (BB-lite supplies σ_MC; the debias supplies
the curvature de-bias + coverage). Keep BB-lite ON.

---

## 1. Continuous-M

### 1a. Supply a single frozen `M_ij` matrix to the writer
The per-process yields are usually a *small* subset of the parameters (most are
systematics/POIs from a response model), so the `sumw2` block alone is not enough;
the general per-event score `s_i(e)=∂lnμ/∂θ_i` lives only in the event loop. It is
**sufficient to support only the frozen `M_ij` form** — a single `nparams²` matrix
accumulated at the expansion point in the event loop and stored once:
```python
# tensorwriter.py
def add_mc_stat_moment(self, M, param_names, *, variance, name="mcstat_M"):
    # M[i,j] = Σ_b (Σ_{e∈b} w_e² s_i s_j)/V_b at nominal
    # variance: "bb_inflated" (V_b = μ_b + Σ_proc sumw2_b) | "bare" (V_b = μ_b)
```
It is stored as an external quadratic term (`hess = -M`) with the `variance`
convention recorded next to it. The fitter consumes it directly as a constant, and
only with `--mcStatDebias continuousM` (otherwise the term is ignored, so the file
does not de-bias a fit that did not ask for it). Because the correct denominator
depends on the fit configuration (§1b), the fitter **raises** if the recorded
convention does not match its bin-by-bin stat setting. **Frozen is enough** because:
(i) the only θ-dependence of `M(θ)=Σ_b Q_b/μ_b(θ)` is the `1/μ_b` weight, and `M`
is itself the leading `O(1/N_MC)` bias correction, so its θ-variation is a
negligible correction-to-a-correction `O(1/N_MC · dlnμ/dθ · Δθ)`;
(ii) the stop-gradient curvature penalty (§1b) already treats `M` as frozen at the
reference each Newton step. No per-bin `Q` (`nparams²·nbins`) and no `1/μ(θ)`
reconstruction at fit time. (`sumw2` gives the diagonal process-norm block as a
free special case if no `M` is supplied.) `M` is symmetric → store the
`nparams(nparams+1)/2` upper triangle; sparse/low-rank if structured.
### 1b. De-biasing the objective (frozen `M`, in the gradient)
`self.M` is the supplied frozen `nparams²` matrix (loaded once; `tf.constant`).
Add to `_compute_nll_components` (RESULTS.md §4b/§7d):
```python
def _compute_mcstat_penalty(self):
    if self.mcStatDebias != "continuousM":
        return None
    th = self.get_x()                                   # full parameter vector
    return -0.5 * tf.reduce_sum(th * tf.linalg.matvec(self.M, th))   # -½ θᵀMθ
```
- `-½ θᵀMθ` (M in the gradient) gives the **de-biased point** `θ̂ = (H − M)⁻¹ g`;
  autodiff produces the de-biased gradient and the Hessian `H − M` automatically.
- **LINEARITY REQUIREMENT (verified in rabbit, RESULTS §9a).** This `θ̂=(H−M)⁻¹g`
  result is linear-Gaussian: it holds only when the de-biased parameters enter the
  prediction `n(θ)` **linearly** (`H` constant). If the map is nonlinear, the data
  Fisher `F(θ)∝(∂n/∂θ)²` grows as the `-Mθ` gradient shifts the minimum and
  *cancels* the `-M` subtraction — no de-bias of point or covariance. rabbit's
  **default POI transform is `rnorm=x²`** (`allowNegativeParam=False`), which is
  nonlinear and defeats continuous-M; the de-biased POIs must use a **linear**
  parametrization (`--allowNegativeParam`, or a linear param-model). Free-floating
  normalizations (the §3 motivation) are linear in `rnorm`, so this is just a flag.
  For genuinely nonlinear parameters use the **k-fold jackknife (§2)**, which de-biases
  via the data-independent `norm^A·norm^B` cross structure regardless of nonlinearity.
  The fitter should warn/error if `continuousM` is requested for nonlinear params.
- `M` is constant → the penalty is a plain quadratic form, `O(nparams²)` per eval
  (`O(nparams)` matrix-free if `M` is supplied factored). No bin sums, no
  reconstruction. If BB-lite is on, the writer should compute `M` with the BB-lite
  variance `μ_b+Σsumw2` in the denominator so the curvature lands at σ₂ (RESULTS.md §7j).
  With the bare variance under BB-lite, `M` is ~2× too large and `H − M` goes
  indefinite (RESULTS.md §9g); hence the recorded `variance` convention (§1a).
  Storing a configuration-independent quantity instead would need the per-bin
  moments `Q_b` (`nparams²·nbins`), which is exactly what the frozen `M` avoids.
  (`"bblite_inflated"`, the name used before full mode and dynamic bin-by-bin
  stat were supported, is read as `"bb_inflated"`.)
- **What bin-by-bin stat already removes.** `M` is the moment of the true
  template noise. When the variance of the profiled β moves with the parameters,
  the profiled likelihood already removes part of it. With
  `V_b(θ) = D_b + Σ_c u_bc(θ)²`, where `u_bc` is the noise standard deviation β
  component `c` models, the profiled per-bin term is `r_b²/(2V_b(θ))`. Its
  gradient `−r²∂V/(2V²)` has mean `−∂V/(2V)` (with noisy templates
  `E[r²] = V`), which de-attenuates on its own: with per-process β (full mode,
  dynamic) this is the errors-in-variables profile, which removes the noise
  floor of the per-process templates, `M_BB = Σ_bΣ_c ∂u_bc∂u_bcᵀ/V_b` (for linear
  parameters; with unit-weight events and per-process scores, all of `M`).
  Penalizing `M` on top removes it twice: `H − M` went indefinite with
  multiplicative full mode and dynamic bin-by-bin stat (RESULTS.md §9t).
  The fitter adds the **compensator** `½Σ_b log(V_b(θ)/V_b,ref)`
  (`Fitter._compute_mcstat_bb_compensator`), whose gradient `∂V/(2V)` cancels
  the profile's term exactly. In the Gaussian case `½ log V` is exactly the
  difference between integrating β out and profiling it, so continuous-M
  minimizes the **marginal** bin-by-bin stat likelihood less `½θᵀMθ`:

      −log L_marginal(θ) − ½ θᵀMθ,   −log L_marginal = −log L_profile + ½ Σ_b log V_b(θ)

  The marginal likelihood is attenuated, and the M penalty removes exactly that.
  `u` per configuration (`_mcstat_bb_noise_scales`):
  - multiplicative types in full mode, and `--binByBinStatDynamic` (any type):
    one component per (bin, process), `u = √sumw2 · n_p(θ)/sumw`;
  - multiplicative types in lite mode: one component per bin, scaling the yield
    of the processes with MC variance (the noise of the total yield only, a
    relative `1/kstat` correction along the well-measured directions);
  - normal-additive, static (lite or full): fixed absolute shifts, no term.

  `D_b` and `V_b,ref = D_b + Σ_proc sumw2_b` are frozen at the reference (the data
  variance for chisq, the prefit expectation for Poisson), as for `M`. The meat
  is the marginal likelihood's curvature, `A + M` (§1c).

### 1c. Covariance (sandwich) — RESULTS.md §8c
The minimized-objective Hessian `A = ∇²L = H_bb − M` is the de-biased *curvature*
(σ₂) and **undercovers**. Report the sandwich:
```python
def cov_mcstat_sandwich(self):
    A = self.hess(...)                 # ∇² of the de-biased objective (bread)
    H = self.hess_full()               # ∇² of the SAME-SAMPLE NLL (no M penalty) = meat
    Ainv = tf.linalg.inv(A)
    return Ainv @ H @ Ainv             # = A⁻¹ + A⁻¹ M A⁻¹ ; H−A = M
```
With bin-by-bin stat whose variance moves with the parameters, `A` includes the
compensator's curvature (§1b) and the meat is that of the marginal likelihood,
again `A + M`.
`hess_full` = the existing `loss_val_grad_hess` evaluated with the M-penalty
disabled (rabbit already toggles BBB off for `impacts_parms`, line ~934 — reuse
that pattern). Matrix-free variant: `Σ·v = A⁻¹ H (A⁻¹ v)` via two HVP solves of
the existing `loss_val_grad_hessp`. Analytic meat (calibration-free, RESULTS.md
§8c); use data-propagated meat only if you accept the calibration factor.

---

## 2. k-fold jackknife  (general: any POI / systematic / param-model parameter)

The robust route. Needs only first moments (the derivative templates of the
leave-one-out samples), `O(k·nparams·nbins)`, and handles arbitrary parameters
because those templates carry the full response structure (RESULTS.md
§7e/§8d/§8f; written there for two halves).

### 2a. Input: `TensorWriter` fold interface

rabbit's `TensorWriter` consumes **filled histograms**, not events — so it cannot
split a process itself. The user (who has the events) fills histograms with an
extra **fold axis** and passes them; the writer slices that axis into folds and
derives the full by projecting it out. Folding is **opt-in per call** via a
`fold_axis` argument (default `None` = no folding); the number of folds `k` is
**inferred from the size of that axis** — no writer-level fold count. `k=2` is the
two-half case; with more folds the noise of the noise-floor estimate from the
division of the events between the folds falls as `1/(k−1)` (§2b).

**Fold-assignment rule (user's responsibility, documented):** when filling, assign
each *generated* event to a fold by something independent of the fitted
observables and constant across oversampled copies — e.g. `fold = hash(gen_event_id)
% k` — added as the fold-axis fill value. All oversampled/smeared copies of one
generated event must land in the **same** fold, so the folds are statistically
independent at the generated-event level (RESULTS.md/MD §5). The writer can't
verify this; the fold axis is named by the user (any categorical/int axis).

**`add_process(h, name, ..., fold_axis=None)` — folds sliced from a named axis;
full DERIVED (never provided twice).** Since `h = Σ_f h[fold]`, the writer projects
the fold axis out for the full template and `sumw2` (`= Σ_f sumw2_fold`, still
needed by BB-lite), and slices it for the folds:
```python
def add_process(self, h, name, channel="ch0", signal=False, variances=None,
                fold_axis=None):
    if fold_axis is not None:
        k = len(h.axes[fold_axis])                       # k inferred from the axis
        folds = [h[{fold_axis: f}] for f in range(k)]    # per-fold slices
        h     = h[{fold_axis: sum}]                      # project out -> full (rest unchanged)
        self.dict_sumw_folds[channel][name] = stack([flat_dense(hf) for hf in folds])
        self.fold_k[channel][name] = k                   # record per-process k for the fitter
    # ... existing full-template / sumw2 handling on h ...
```
`fold_axis=None` (default) → ordinary unfolded process (existing behaviour
unchanged). A process passed with `fold_axis=None` while *other* processes are
folded is **MC-stat-EXEMPT** (data-driven/analytic): stored as `norm_full/k` in every
fold, identical across folds, so it drops out of the de-bias (correct — no MC
noise). All folded processes must share a common `k` (any `k ≥ 2`). The writer
never asks for, nor checks, a separately-supplied full against the folds.

The folds always sum to the stored full template, and no fold is negative (so no
leave-one-out prediction is):
- as for any process, the full template is clipped at zero unless
  `allow_negative_expectation`; bins with a negative fold (negative weights) are
  written without fold structure, each fold the clipped full / `k` with no split
  variance, and a warning counts them. The de-biasing does not act on those bins;
- a folded process without any MC-stat variance (for example excluded from
  bin-by-bin stat by zeroing its variances) is written as MC-stat-exempt, folds =
  full / `k`, so the de-biasing does not remove noise declared absent;
- with `variances=`, the per-fold variances are multiplied by the factor the given
  variances apply to the full template's own variances.

**`add_systematic(..., fold_axis=None)` — same convention; split only if it shares
the MC.** Pass `up_hist`/`down_hist` carrying the (named) `fold_axis` to give each
leave-one-out sample its own variation (full up/down derived by projecting it out).
Omit `fold_axis`
(default) → the usual axis-free up/down, logk **shared** across folds — the common
case (smooth / analytic / independent-sample systematics; the nominal fold split
already de-biases the dominant nominal-template noise via `norm_f·norm_g`).
Sharing logk is the recommended default: the dominant MC-stat effect is the
nominal-template (and its derivative) noise; with shared logk, `∂n_f/∂θ =
logk · norm_f`, so the cross products `norm_f·norm_g` of different folds already
de-bias the nominal noise. Split logk only for systematics whose up/down
histograms reuse the nominal MC sample.

The split logk is that of the **leave-one-out samples**, not of the single folds:
sample `r` omits fold `k−1−r` (`common.leave_one_out_sums` and
`Fitter._leave_one_out_templates`). At `k = 2` each sample is one original fold, and its logk is the one the writer would give the systematic if
only those events had been simulated, with the same `kfactor` and symmetrization.
It cannot be recovered from the logk of the single folds: `Σ_g N_g e^{κ_g} ≠ N e^κ`
beyond first order, and the pair symmetrization and `kfactor` are not linear in
the yields. (On a real tensor, merging the logk of the folds missed the logk of the
merged sample by 5–8% of its deviation for well-behaved variations and by up to
30% for others.)

A folded up/down pair takes any `symmetrize` mode; `linear`/`quadratic` split it
into `SymAvg` and `SymDiff` in every leave-one-out sample, as for the full pair
(`TensorWriter.fold_symmetrize_modes`). A folded systematic gets the full logk
(`(k−1)/k` of it for the additive `normal` form) in every sample in the bins where
its process has no fold structure (a negative fold, or no MC-stat variance), and
the full relative variation in **every** replica if any replica falls below
`TensorWriter(mcstat_fold_min_kstat=3)` effective events (`sumw²/sumw2`, 0 disables
the cut). Applying this cut to only some replicas can change the first-order
response to a nuisance. In a bin with fold counts `[2,1,1,0]` and an additive
shift `[0.4,0,0,0]`, replacing just the smallest replica's shift gives a
jackknife response of 0.2. Applying the full relative shift to all four restores
0.4. For `log_normal` the writer uses the full logk. For `normal` it multiplies
the full additive shift by the sample's fraction of the nominal.

The fitter's `--mcStatFoldMinKstat` uses the full sample's effective count.
It removes both the nominal and the variations from the split in that bin.
If any multiplicative ratio is undefined (empty nominal or varied sample,
or a sign flip), all replicas share the full slope in that bin for that
systematic. This preserves migrations that a zero nominal cannot represent by
multiplication and supplies the slope at the mean split. Additive migrations into
an empty replica are retained unless the full template is empty or the
low-count rule applies. `zero_syst_low_neff` zeros the full and replica
slopes together. New files record
`mcstat_fold_variation_policy = "shared_per_bin"`. The reader warns about older
split inputs. Regenerate them to pick up these changes.

**On `write()`** — extra HDF5 datasets (attributes `mcstat_fold_k` = `k` and
`mcstat_fold_logk` = `"leave_one_out"`):
- `hnorm_folds`: dense mode `[k, nbinsfull, nproc]`; sparse mode `[k, nnz]`, the
  fold values on the sparsity pattern of the sparse `hnorm_sparse` (so the folds
  keep the sparsity of the nominal templates; a fold entry where the full template
  is exactly zero is dropped with a warning);
- `hsumw2_folds`: the per-fold MC-stat variances (the fold histograms'
  variances, `Σ w²` per fold; fold histograms need weight storage) in the same
  layout, zero for MC-stat-exempt processes; required by the split-contrast meat
  (§2c). Inputs written before it was added are refused;
- split logk (systematics added *with* a `fold_axis`; else logk is shared), of the
  leave-one-out samples: dense `hlogk_folds` `[k, nbinsfull, nproc, (2,) nsyst]`,
  where shared entries replicate the full logk — unchanged for `log_normal`,
  `(k−1)/k` of it for the additive `normal` form, the share of the events in the
  sample; sparse `hlogk_folds_delta` `[k, nnz, nfolded]`, the delta against the full
  logk over symmetric folded systematics only, plus `hmcstat_folded_syst_idx`.
  Sparse additive shifts store `k/(k−1) · shift_sample − shift_full` and require
  the attribute `mcstat_fold_additive_delta = "full_normalization"`. Inputs with `k > 2` written before (attribute
  `mcstat_fold_logk` missing: logk of the single folds) are refused; for `k = 2` the
  two are the same;
- the existing full `hsumw`/`hnorm`/`hlogk` unchanged (`= Σ_f folds`).
`inputdata.py` loads `indata.norm_folds`, `indata.sumw2_folds`, `indata.logk_folds`,
`indata.logk_folds_delta` (`None` ⇒ unavailable). Storage: `k×` the nominal
templates (`k×nnz` in sparse mode). Dense split logk includes all systematic
columns. Sparse storage includes only the folded columns. For more than eight
folds, prefix and suffix sums build every omitted-fold sum in linear time.
This also avoids subtracting a dominant fold from a rounded total.

**Fitter consumption (the replicas):**
- replica `r` is the sample without fold `k−1−r` at the full normalization:
  `norm_r = k/(k−1)·Σ_{f≠k−1−r} norm_folds[f]` (`Fitter._leave_one_out_templates`; for
  `k=2` the ×2 rescale of a fold), with the split logk `[r]`.
- A systematic shared across folds applies the full-sample variation to every
  replica: the multiplicative (`log_normal`) factor, or the full additive (`normal`)
  variation. An additive split logk is rescaled by `k/(k−1)` like the nominal.
- `Fitter._compute_replica_yields` evaluates the `k` replicas in one batched
  contraction, dense or sparse. Cost of the objective: `k + 1` likelihoods instead
  of the 3 of two halves; memory of a split logk: `k` times the full one (dense).
- Bounded deviations (`--mcStatFoldBound κ`, off by default, 0.5 for the
  W-mass fits; `log_normal` split logk). Per (replica, bin, process) the exponent
  `E_r = Σ_s logk_r,s θ_s` is replaced by `E + d_r` about the full-sample
  `E = Σ_s logk_s θ_s`, `d_r` a bounded function of the deviations `x_r = E_r − E`. The
  jackknife combination is a bias correction to second order in them: for equal
  nominal templates the expectation term of a template is
  `N e^E [k − (k−1)/k Σ_r e^{x_r}] = N e^E [1 − s²/2 − …]`, `s² = (k−1)/k Σ_r x_r²` the
  jackknife estimate of the variance of its exponent (the `x_r` add up to zero to
  first order), the noise-floor subtraction being the `s²` term. The higher
  orders, the exponential extrapolation of the folds' fluctuations, make it
  negative at `s ~ 1` (two halves deviating by `±x`: `N e^E [2 − cosh x]`, at
  `|x| = acosh 2`) and unbounded beyond. A template of a few MC events with large
  weights in one fold
  gets there at `|θ| ~ 1`, and coherently many nuisances sharing one fold's
  fluctuation at small `θ` each, and the minimizer runs away (W-mass fit:
  `recoil_stat` on Z→ττ and W→τν templates of a few MC events; with the
  isolation/mT sidebands the recoil calibration systematics and the isolation
  efficiency stat variations on W→τν templates of ~7 effective MC events).
  - `taper` (default, `--mcStatFoldBoundForm`): `d_r = x_r/(1 + s²/κ²)`. Slope 1
    and no curvature at `x = 0`, so value, gradient and curvature at the nominal
    point are unchanged and the change at small `x` is `O(x³/κ²)`; the size of the
    `d_r` (`s` with `d` for `x`) is at most `κ/2`, at `s = κ`, and `d → 0` for `s ≫ κ`:
    far out a replica follows the full-sample variation, as with the shared logk.
    The nominal folds still differ, so the objective there is that of a shared
    systematic, not the ordinary likelihood.
  - `tanh` (for comparison): `d_r = x_r (κ/s) tanh(s/κ)` keeps a size `κ` for all
    `s ≫ κ`. A template held there enters the objective (`k = 2`) as
    `ν (2 − cosh κ) − n log ν` instead of `ν − n log ν`, which favours
    `ν = n/(2 − cosh κ)` (+15% at κ = 0.5): the fit gains by pushing templates into
    the bound. On the W-mass fit the `recoil_stat` pulls grew with κ (rms 0.19,
    0.34, 0.73 for κ = 0.3, 0.5, 0.6 against 0.065 with shared logk) and σ(mW)
    moved by 15%.
  For k > 2 all replicas of a template get the same factor. This preserves a
  vanishing sum of first-order deviations when the unbounded sum vanishes. The weights of the jackknife are `k` and `(k−1)/k`: with a
  factor of its own for each replica the sum would leave a first-order remainder
  `(k−1)/k Σ_r d_r`, larger than the second-order correction itself. For `k = 2` the
  two halves deviate by opposite amounts to first order, and each has its own
  `s = |x|` (as before the generalization to any `k`).
  For non-negative folds the Poisson expectation term is at least
  `[k − (k−1) e^{√k d_max/(k−1)}] N e^E`, `d_max` the largest size of the `d_r` (reached
  with all the events of the template in one fold), for `k = 2` `[2 − e^{d_max}] N e^E`:
  bounded below for `d_max < (k−1)/√k·log(k/(k−1))` (`log 2` for `k = 2`), i.e.
  `κ < 1.39, 0.86, 0.66, 0.48` for `k = 2, 4, 8, 16` with the taper and half of that
  with tanh. This is what the bound guarantees: the log terms of the replicas,
  `+(k−1)/k n log n_r`, still go to −∞ where a replica's prediction vanishes and the
  full one does not, e.g. when a free normalisation sends to zero the one process
  whose events are not all in the fold left out (for `k = 2`: two processes with
  folds `[100, 0]` and `[0, 100]` in a bin). That holds for the
  jackknife of the nominal folds alone too, with or without split logk. At the
  ordinary minimum of the W-mass fit (`k = 2`) `|x| ≤ 0.11` everywhere (99.99% of the
  templates below 0.024). The additive `normal` form is not bounded.
- Shared logk for noisy templates (`--mcStatFoldMaxDeviation τ`, off by default,
  0.1 for the W-mass fits). Even where the bound protects the
  expectation term, the noise-floor estimate can be unreliable: it comes from `k − 1` independent fold differences per
  template. On templates of a few MC events with large weights the `k = 2`
  estimate (one difference, as large as the noise itself)
  over-subtracts, the de-biased curvature along the coherent direction of their
  nuisances is flat or negative at the ordinary minimum, and the fit drifts until
  the bound stops it, so the result depends on κ (W-mass fit with split
  `recoil_stat`, taper: mW −17.7 ± 10.4, −16.9 ± 11.0, −15.5 ± 13.3 MeV for
  κ = 0.3, 0.5, 1.0; tanh worse, with `recoil_stat` pulls up to rms 0.73). The
  (bin, process) templates whose fold deviation norm `√(k−1)·max_r |c_r|₂` over all
  systematics exceeds τ therefore take the shared logk in every replica
  (`Fitter._share_noisy_fold_templates`, dense: `logk_folds`, sparse: the
  delta set to 0); the decision depends on the templates only and is logged. For
  a symmetric systematic `c_r,s = logk_r,s − logk_s`; for an asymmetric one
  `c_r,s = |Δlogkavg| + |Δlogkhalfdiff|`, since they enter the exponent with `θ`
  and `θ α(θ)`, `|α| ≤ 1`. A replica lacks one of `k` folds, so its deviation has
  `1/(k−1)` of the MC-stat variance of the template's variation: with the factor
  each replica measures that uncertainty on the full-sample scale. The maximum
  over replicas can still grow with k, so check the fraction flagged when
  changing k. `|c_r|₂` is
  the largest change of a replica's exponent
  per unit `|θ|` along any combination of nuisances, reached along the most
  unfavourable one (for an asymmetric systematic at `|θ| ≥ 1`). For the additive
  `normal` form the shared logk is `(k−1)/k` of the full one in each sample, and the
  deviation of a sample's variation from it is taken relative to its nominal
  `(k−1)/k |n|`, the fractional change of a rescaled replica per unit `θ`, which is
  the `log_normal` exponent deviation to
  first order (an absolute deviation would make τ a number of events). An empty
  replica does not enter the `log_normal` norm: it predicts zero whatever its logk,
  which the writer sets to 0 (an additive variation of one does count).
  The norm has no gap but a tail of low-statistics templates:
  in the W-mass fit (`k = 2`) 95% of the MC yield is below 0.003, and above 0.1 lie 96
  templates (6·10⁻⁵ of the MC yield; W→τν and Z→ττ) without the sidebands and
  12281 (2·10⁻⁴, median kstat ~16) with the isolation/mT sidebands; the runaway
  templates had 0.75 (Z→ττ, `recoil_stat`) and 1.0–1.2 (W→τν, ~7 effective MC
  events).
- Templates out of the fold structure (`--mcStatFoldMinKstat n`, off by default;
  3 with the photon-induced samples in the W-mass fits). The (bin, process)
  templates whose full-sample kstat `(Σw)²/Σw²` is below `n`
  (`Fitter._opt_out_low_kstat_fold_templates`) get `1/k` of the full nominal in
  every fold, the shared logk (`(k−1)/k` of the full one for `normal`) and no split
  variance (`sumw2_folds = 0`): they enter like the templates of a process added
  without folds, MC-stat-exempt, without bias correction and without a split-meat
  contribution. Only templates with a fold structure (a non-zero per-fold
  variance) are concerned; processes added without folds and the bins written
  without fold structure already enter that way. A fold estimate of a few events
  is noise (W-mass fit with photon-induced samples: single-event templates, all
  in one fold, made the de-biased curvature non-positive-definite), which the
  jackknife cannot correct.

This needs **no `nparams²` moment** — only first-moment fold templates,
`O(k·nparams·nbins)`.

### 2b. Objective: the delete-one jackknife (RESULTS.md §8d for two halves, §9v)
The estimator is Quenouille's jackknife applied to the likelihood as a function of
the templates: with `L_full` of all the simulated events and `L_r` of the `k`
leave-one-out samples at the full normalization (the replicas of §2a),

    L_cf = k·L_full − (k−1)/k · Σ_r L_r .

A smooth function of the templates has a bias `c/N_MC + O(1/N_MC²)`; `L_r` has the
same `c` with `k/(k−1)` times the `1/N_MC`, and the combination removes it, whatever
the likelihood and the parameters. The weights add up to one. For `k = 2` this is the
two-half jackknife `2L_full − ½L_A − ½L_B`.

For a Gaussian data term with derivatives additive across folds, let `J_f`
be the raw derivative templates of the folds
(`J = Σ_f J_f`). The self terms `J_fᵀDJ_f`, which carry the noise floor, cancel in the
Gauss–Newton Hessian:

    k JᵀDJ − (k−1)/k Σ_r J_rᵀDJ_r = k/(k−1) Σ_{f≠g} J_fᵀDJ_g ,

the average over **all fold pairs** (complete U-statistic, RESULTS.md §9i), and,
the replicas averaging to the full templates, the score is `JᵀD(y−n)` plus the
cross-fit correction. So the point (gradient = cross-fit score) and the curvature
are de-biased by the same objective, in either `--covMode`. (Until §9v the
objective used the folds for one split into two halves, `L_cf = k²/(2ab) L_full −
a/(2b) L_A − b/(2a) L_B`, and averaged over the fold pairs in the `--covMode
fisher` curvature only.)

*What more folds buy.* Given the simulated sample, the division of its events
between the folds is an extra, arbitrary randomness. For unit-weight templates the
variance it adds to the curvature along a direction `u` is
`2/(k−1) Σ_b [(Σ_j n_bj u_j²)² − Σ_j n_bj u_j⁴]/V_b²` (tested in
`test_kfold_ustatistic_unbiased_and_variance_reducing`): it falls as `1/(k−1)`. For
Gaussian template noise it is half of the variance of the curvature estimate at
`k = 2`, so the total scatter goes down by at most `1 − 1/√2 = 29%` (18, 24, 29% for
`k = 4, 8, ∞`). The other half is the noise of the simulated sample itself, which
no use of the same events removes. The remaining bias, `O(1/N_MC²)`, is
`k/(2(k−1))` of that of two halves. Rare templates gain more: with two halves the
noise floor of each is estimated from one difference (a χ² with one degree of
freedom), with `k` folds from `k−1`. Nothing is gained for a template whose
variation is that of a single event with a large weight, which is in one fold
whatever `k`. The cost is `k + 1` likelihoods (3 for `k = 2`).

*Bin-by-bin stat.* Each jackknife term is its own **profiled** likelihood,
`L_X,bb(θ) = min_β [ln(n_X β) + lbeta(β)]`, all with the full-sample kstat
(`Fitter._profiled_replica_terms`), and the constraint term of each enters with its
term's weight. The jackknife removes the `O(1/N_MC)` bias of a smooth function of
the templates, and the profiled likelihood (its minimum over β included) is that
function. The kstat stays the full sample's because it is part of the function:
per-replica kstat would make the bin-by-bin stat variance itself a `1/N_MC` "bias"
that the jackknife removes, leaving the likelihood without bin-by-bin stat.
For a Gaussian term with normal-additive β, `L_X,bb = (y − n_X)²/(2V)`,
`V = D + σ²_MC`, and the de-biased curvature `Σ_X c_X J_XᵀJ_X/V` has the noise floor
removed with weight `1/V`. The earlier design (§9g) instead applied the
full-sample β to the halves; that gives `e²/(2V) − Σ_rΔ_r²/(4D)` (k = 2), which
removes the floor with `1/D`, over-subtracting by `1 + ρ`; at `ρ ≈ 1` the bread
went indefinite for every bin-by-bin stat type (RESULTS.md §9u).

Where the bin-by-bin stat variance moves with the parameters (§1b), write
`V = D + Σ_c u_c²`. Let `S = Σ_c f_c u_c²` be the modeled variance removed by
the split. Each `f_c` is the fraction of that component's nominal MC variance
carried by folded processes after opt-outs. Full and dynamic modes use one
fraction per process. Static multiplicative lite mode has a single scale for
all active processes, so it uses their aggregate fraction per bin.

In the Gaussian approximation the jackknife leaves `E[r²] = V − S`.
The fold objective therefore adds the compensator

    ½ Σ_b [ S_b(θ)/V_b(θ) − S_b,ref/V_b,ref ].

This centres the expected profiled term for the noise model. Without any
split variance it vanishes. If all templates are split it reduces to
`½Σ_b D_b (1/V_b,ref − 1/V_b(θ))`, which cancels the anti-attenuation of the
profile (§9u of RESULTS.md). Applying the latter expression to shared
backgrounds can bias their fitted normalization. The full-sample meat still
uses the marginal likelihood term `½Σ log V`.

### 2c. Covariance (sandwich) — same as §1c, both bread & meat follow `--covMode`
`Σ = A⁻¹ H A⁻¹` with bread `A` = de-biased curvature, meat `H` = full-sample
curvature, **both in the selected `--covMode`** (don't mix):
- For `fisher`, the data terms are `A = k JᵀDJ − (k−1)/k Σ_r J_rᵀDJ_r` and
  `H = JᵀDJ`, where `J` comes from the full prediction and `J_r` from replica r.
  For additive fold contributions, `J = mean(J_r)` gives the pairwise identity
  above. With nonlinear split logk, the mean of the replica slopes can differ
  from the full slope at order `1/N_MC`. Using the full slope also makes the
  Fisher and observed data terms agree when all replica residuals vanish
  at common fixed variance. In general `H − A` need not be positive semidefinite.
- `observed`: `A = ∇²L_cf` (naive jackknife Hessian), `H = ∇²L_full` → consistent
  (matching residual·∂²μ in both).

**Split-contrast meat** (`Fitter.mcstat_split_meat`, added to the meat in both
modes, dense and Hessian-free). The cross-fit score depends on the realized split
of the events between the folds, through products of the replicas' deviations in
the templates and in their derivatives (`k = 2`, Gaussian: `g_b = −(J_b e_b +
δ_b Δ_b)/V_b`). Its variance is not in the full-sample meat; it is second order
in the noise floor (`~ M ρ/(1+ρ)`), so it matters only where the floor is
comparable to the information, and there it made the fold methods under-cover
(RESULTS.md §9u: 0.59 pooled at `ρ = 1`). It is propagated from the fold
templates `F` through the objective itself:

    B_split = X C Xᵀ,   X = ∂²L_cf/∂x∂F,   C = diag(v) − v vᵀ / Σv

with `v` the stored per-fold variances, per (bin, process): `C` is the covariance
of the fold templates given their sum, so the full sample, whose noise is the
full-sample meat's, is held fixed. Expand the score in the split noise
`z` to second order, `g ≈ g₀ + Gz + zᵀKz`. For two folds with exchangeable
responses the linear term vanishes by symmetry. Propagating `X(z) C X(z)ᵀ` at the realized
split would double the quadratic part: for Gaussian `z`,
`E[(2Kz)ᵀC(2Kz)] = 4 tr(KCKC) = 2 Var(zᵀKz)` (Isserlis). So `X` is evaluated at the
realized split and at the mean split `z = 0` (every fold the fold mean `F̄`, with the stored
replica variations held fixed), and with
`L = X(0) = G`, `Q = X(z) − X(0) = 2Kz`

    B_split = L C Lᵀ + ½ Q C Qᵀ,

whose expectation is exactly `Var(g | full sample)` for any mix of linear and
quadratic dependence under the Gaussian approximation. The
direct implementation accumulates the weighted scatter with an online mean.
For a new row y with weight v and previous total weight W, the increment is
`W v/(W+v) (y−mean)(y−mean)ᵀ`. A zero total gives zero weight. This takes
k−1 matrix products per contribution and process for the systematic block.
The autodiff route uses mixed derivatives without forming `X`. `Xᵀp` is the gradient with respect to
`F` of `p·∇ₓL`, and `Xw` the gradient with respect to `x` of `w·∇_F L`, mixed second
derivatives of the actual objective (four per column). So every likelihood,
bin-by-bin stat profile, systematic type and parameter is covered without a
Gaussian derivation.

The full-sample meat (`JᵀJ/V` with the noisy `J`) also omits a second-order term:
the Jacobian and the residual share the template noise, and Isserlis adds
`(Σ_c u_c∂u_c)(Σ_c u_c∂u_c)ᵀ/V² = ¼∂V∂Vᵀ/V²` per bin to the score variance (`u` the
template-noise scales of §1b), for every method including continuous-M. It is
not included: on the validation toy it is about 2% of σ along the degenerate
direction, below what the toys resolve. Systematics with per-fold variations (split logk) contribute
through the nominal fold templates only. On an Asimov dataset the residual-
dependent `X` is averaged over the data points `y = μ ± √var` (exact for a
per-bin quadratic dependence), as the expected meat requires.

Both modes are valid robust covariances; they differ as in §2d (nonlinear toy,
curvature bias / RMS vs `F_true`):
- observed full Hessian `H_full`: bias +358 (M=157 + same-sample residual·∂²μ=201), RMS 1950;
- observed jackknife Hessian `∇²L_cf`: bias +156 (M removed; residual·∂²μ → *cross* +100), RMS 1950;
- fisher cross-half `F_ch`: bias +56, RMS 1078.
So `observed` is fully valid (the residual·∂²μ contamination is *milder* than the
undebiased Hessian — the cross structure halves it, +201→+100); `fisher` drops it
entirely (no residual bias, ~2× lower variance) and is cheaper. Matrix-free `Σ·v`
via the existing HVP machinery in either mode.

*Implementation of the GN curvature.* `F = ∇²L_obj − ∇²ln_obj + Σ_i c_i J_iᵀDJ_i`,
where `ln_obj` is the objective's profiled data terms (bin-by-bin stat constraint
and compensator included, `Fitter._profiled_data_nll`) and the last two pieces
are evaluated together as the Hessian of `S(x) − ln_obj(x)`, with the
Gauss–Newton surrogate
`S(x) = ½Σ_i c_i r_iᵀDr_i`, `r_i = n_i(x) − stop_gradient(n_i(x))`. The residual
vanishes identically at the evaluation point, so only `JᵀDJ` survives; the Hessian
goes through the same reverse-over-reverse jacobian as the ordinary one
(`O(nparams)` backward passes, each linear in nbins), and no `[nbins, nparams]`
Jacobian is materialized. `D` is constant, the curvature of a profiled term:
`1/(V + σ²_bb)` (chisq), `(C + diag σ²_bb)⁻¹` (covariance fit), `1/(n_ref + σ²_bb)`
(Poisson, with the full prediction for every term), with
`σ²_bb` the variance bin-by-bin stat assigns to the prediction (0 without it). The
`J_i` are derivatives of the raw predictions without β. Fold self terms
cancel exactly for additive fold contributions with common weights. This drops the residual-dependent curvature of the
profile (including the `r²` terms of a parameter-dependent variance) together
with the compensator that cancels them, so `F` matches the expectation of the
observed bread.

Dropping a term is its expectation only if it vanishes on average. Where the
bin-by-bin stat variance moves with the parameters (full mode, dynamic) the
dropped terms of a **marginal** bin-by-bin stat term (profile + `½ log V`, with
`E[r²] = V`: the fold methods' meat and the continuous-M objective) do not: the
`r²` terms of `V(θ)` with the compensator average to `+½ ∂V∂Vᵀ/V²`, and the cross
term `2r (J∂Vᵀ)_sym/V²` to `−∂V∂Vᵀ/V²`, since the template noise enters both the
residual and the Jacobian (`E[rJ] = −Σ_c u_c∂u_c = −∂V/2`). The Gauss–Newton form
therefore adds their expectation, `−½ Σ_b ∂V_b∂V_bᵀ/V_b²`
(`Fitter._gn_marginal_variance_term`, a zero-residual surrogate in
`W_b = ½Σ_c u_bc²`). For the fold objective the profiled term has the centred
compensator above, with `E[r²] = V − S`, and no marginal term is added. `--covMode observed` uses the actual
Hessians and is unaffected. One difference remains between the two modes: at the
fitted point the squared residuals fall short of their expectation, which only
the observed bread sees (a few percent of the curvature along weak directions,
largest for the non-Gaussian gamma profile); `observed` is the safer choice for
full and dynamic bin-by-bin stat.

### 2d. `--covMode` on the *standard* (undebiased) covariance
`--covMode` applies here too (it's the `mcStatDebias=none` instance of the same
axis). rabbit currently inverts the observed Hessian `∇²L_full` (= `observed`).
The `fisher` option `JᵀD J` (`J=∂n/∂θ` via `ForwardAccumulator` JVP, `D=diag(ℓ'')`)
is a cheap win even with no de-biasing (`demo34_residual.py`): it drops the
residual·∂²μ term → ~2× lower curvature variance (more stable σ) and removes its
`+201` self-correlation bias (so it undercovers slightly *less*), and is *cheaper*
than the full Hessian (no ∂²μ). Caveat: `fisher` does **not** remove the dominant
`M` Fisher-self-term bias (`+157`) — that still needs the de-bias (§1/§2); it is a
curvature cleanup, not a coverage fix. The case is strongest with finite MC (the
residual·∂²μ is MC-contaminated, not the benign Efron–Hinkley observed-vs-expected
difference of the infinite-MC limit). Because `--covMode` is uniform across the
standard cov and the de-biased bread/meat (§1c/§2c), the two stay consistent.

---

## 3. What to store, by parameter type

| parameter kind | continuous-M | k-fold jackknife |
|---|---|---|
| free-floating process norms | **`sumw2` (already stored)** → diagonal M, exact, O(np·nbins) | fold norms `norm_folds` |
| systematics (logk), param models | derivative-template variances (NEW input) OR matrix-free M·v | logk of the leave-one-out samples (carries full response, no extra moments) |
| large `nparams` | matrix-free `M·v` (one JVP), store nothing beyond `sumw2` | fold templates O(k·np·nbins); matrix-free `F_ch·v` |

Recommendation: ship **continuous-M (diagonal, from `sumw2`)** first — it's a pure
fitter+covariance change, no input format change, and covers the
free-floating-normalization analyses (the original motivation). Add the **k-fold
jackknife** for the general case (requires the input-format extension but no `nparams²` moment
and handles arbitrary parameters + nonlinearity).

---

## 4. Patch surface (as implemented)

- `tensorwriter.py`: `add_process(..., fold_axis=)`, `add_systematic(..., fold_axis=)`,
  `add_mc_stat_moment(M, param_names, *, variance)`; `write()` adds `hnorm_folds`,
  `hlogk_folds` / `hlogk_folds_delta` and the moment's `mcstat_variance` attribute.
- `inputdata.py`: load `norm_folds`, `logk_folds`, `logk_folds_delta`,
  `mcstat_moment_variance`.
- `fitter.py`:
  - `__init__`: `--mcStatDebias`, `--mcStatDebiasCov`, `--covMode`; `_build_mcstat_M`,
    `_check_mcstat_moment_variance`, `_init_mcstat_folds`.
  - `_compute_replica_yields`: batched predictions of the leave-one-out replicas.
  - `_compute_nll_components`: the jackknife ln (`_jackknife_terms`); the M
    penalty is an external term, kept only for `continuousM`.
  - `fisher_curvature`, `fisher_curvature_full` (`_fisher_core`), `cov_mcstat_sandwich`,
    `cov_twohalf_sandwich`, `cov_dataprop_sandwich`.
- `bin/rabbit_fit.py`: bread = observed or GN curvature; reports the sandwich and
  decomposes the de-biased curvature in the impacts, with the sandwich excess as the
  `mcStatDebias` impact group (`workspace.py`).
- `sharding.py`: multi-device fits refuse these options (the replica yields are
  not sharded).

All differentiable, all through the existing `loss_val_grad`/`loss_val_grad_hessp`
paths — no change to the minimizer interface. The de-biasing is purely additive
terms in the scalar NLL + a post-fit sandwich.

## 5a. Minimization, goodness of fit, `--noHessian`, scans

**Warm start.** The de-biased objectives are only *locally* convex. The Poisson
jackknife contains `+(k−1)/k y ln n_r` for each replica, which goes to `−∞` as its
prediction `n_r → 0⁺` while the full one stays positive; the continuous-M
penalty `−½θᵀMθ` outgrows a Poisson likelihood far from the minimum. From a far
start, such as the blinding offsets (std 5), the minimizer can slide toward that
boundary. `Fitter.minimize()` therefore first minimizes the ordinary likelihood
(the `--mcStatDebias none` objective: the data term on the full templates, no M;
every other term shared) and starts the de-biased fit from its minimum, which
lies within O(σ) of the de-biased one, inside its convex basin. Skipped for a
quadratic objective (closed-form solve). Separately, the scipy loss maps a
non-finite value to `+∞`: scipy's trust-region update compares
`ρ = actual/predicted reduction` with thresholds, and every comparison on a NaN
`ρ` is False, so the radius never shrank and the same rejected step was proposed
until `--earlyStopping` (and again after each restart). Far-start scan on a
60-bin toy (RESULTS.md §9r): with both, no failures out of ~40 feasible starts
at any MC statistics; without the warm start, 8/40 and 6/41 at 200 and 2000
events per fold per bin.

**Asimov datasets** (`Fitter.set_mcstat_asimov`, called by `rabbit_fit.py` for
`-t -1` and by `rabbit_limit.py` for its Asimov datasets; a no-op without
de-biasing). Asimov data are the expected yields of the noisy templates
themselves, so they carry no attenuation and the de-biasing overshoots: the
de-biased objective is not stationary at the generating point `x₀` (continuous-M
gamma-lite at ρ ≈ 1: minimum at 1.13 for a true 0.42; RESULTS.md §9u), although
the estimator's expectation over data and template fluctuations is `x₀` by
design. The objective gets `−g₀ᵀ(x − x₀)`, `g₀` its gradient at `x₀` on the Asimov
data: the minimum is `x₀`, and being linear the term leaves every Hessian
unchanged, so scans, contours and limits on Asimov are centred at `x₀`. The
observed curvature at Asimov is not the expected one either: the bin-by-bin stat
compensator stands in for `E[r²]` while the residuals vanish, and the
leave-one-out terms keep residuals `−Δ_r`. The Gauss–Newton bread and meat (§2c)
are the
expectations of the observed ones and do not depend on the data, so an Asimov
dataset of a de-biased fit uses `--covMode fisher`; its sandwich equals that of
real data at the same point. (Omitting the compensator instead would neither
remove the overshoot, which is there without any compensator, nor fix the fold
methods' curvature.)

**Goodness of fit at the de-biased minimum.** The statistic is the same as for
an ordinary fit: `q = 2·(L_cf(θ̂) − L_sat)` = 2·(reduced NLL), the de-biased
objective *including* bin-by-bin stat at its own minimum (the jackknife weights
sum to one, so `L_cf` vanishes at the saturated point like the ordinary
likelihood). Only its reference distribution differs (`Fitter.mcstat_gof`).
Per bin, with `e = y − n` the full residual (variance `V(1+ρ)`, data and MC),
`Δ_r = n_r − n` the MC deviations of the `k` replicas (independent of `e`; they add up
to zero to first order, and `(k−1)/k Σ_r Δ_r²` is `σ²_split` times a χ² with `k−1` degrees of freedom
divided by `k−1`), and `s` the fraction of
`e` that bin-by-bin stat leaves in the data term (a profiled term's curvature in
its residual is `s/V`), each jackknife term being separately profiled (§2b), to
leading order

    q_b·V = s·[e² − (k−1)/k Σ_r Δ_r²]

When all MC variance is split,

- without bin-by-bin stat (`s = 1`) this is the cross-fit χ²
  `k/(k−1) Σ_b D_b Σ_{f≠g} (y/k−n_f)(y/k−n_g)` of the raw fold predictions `n_f`
  (exact for chisq; `Σ_b D_b (y−n_A)(y−n_B)` of the two halves for `k = 2`): the MC
  fluctuations cancel in its mean, `E[q_b] = 1`;
- with it (`s ≈ 1/(1+ρ)`), `E[q_b] = s(1+ρ) − sρ = s`: β absorbs part of both the
  common MC fluctuation and the folds' disagreement. A mismodelling shift `d` in the
  bin still raises `E[q_b]` by `d²/(V+σ²)`, exactly as in the ordinary
  bin-by-bin-stat saturated test.

So `q` is a weighted χ² `Σ_b λ_b z_b²` (`λ_b = s_b(1+ρ_b)`, minus the fitted
parameters: mean `Σλ_b + n_constrained − tr(A⁻¹H)`, `tr(A⁻¹H)` the effective
number of fitted parameters from the sandwich bread and meat), moment-matched to
`c·χ²_ν`, plus an approximately Gaussian `G` with mean `−Σs_bρ_split,b` and
variance `Σs_b² 2ρ_split,b²/(k−1)`. Here `ρ_split = σ²_split/V` uses only
folded variances, excluding shared backgrounds and opted-out bins.
The residual still includes all MC variance. Thus the leading mean per bin
before fitting is `s(1 + ρ − ρ_split)`. The p-value is `P(c·χ²_ν + G ≥ q)`. `q`
excludes the bin-by-bin stat compensator (an offset of order `Σρ_b`). `s_b`
is taken from the fit itself, `s_b = 1 − ∂n̂_b/∂y_b` of the profiled prediction,
so it holds for any bin-by-bin stat type and mode; `ρ_b` is the MC variance of
the prediction over the data variance. The fit result stores
`mcstat_gof_pvalue`/`_mean`/`_var`, and `rabbit_plot_hists.py` uses the p-value.

*Approximations.* This reference is a large-count (leading-order) result: the
per-bin decomposition is the second-order expansion of the data term around `y`
(exact for chisq, leading order for Poisson), and the shape is moment-matched
(weighted χ² plus a Gaussian `G`). The ordinary saturated test also relies on
large counts (Wilks), but as a genuine likelihood ratio its χ² limit is generic;
the de-biased objective is not a likelihood. An approximation-free alternative,
left as a follow-up, is a parametric bootstrap of the whole sampling process:
Poisson pseudo-data from the fitted prediction, MC fold templates resampled from
their own (Poisson or effective-count) distribution around the observed ones,
refit, recompute `q`.
Under `--noHessian` the parameter count stands in for `tr(A⁻¹H)`. Not available
for continuous-M, whose objective contains `−½θᵀMθ`, which depends on the origin
of θ and is no goodness-of-fit measure. Calibration on rabbit toys: RESULTS.md
§9r.

The sandwich meat is the curvature of the whole ordinary objective, every term
of `_compute_nll` (constraints, bin-by-bin stat, external terms, regularization)
with the data term on the full templates; the bread is the same for the
de-biased objective. `--mcStatDebiasCov dataPropagated` propagates the variance
of the full templates (`sumw2`), so it is refused for the fold methods, whose
objective depends on the fold templates.

**Saturated projection tests** (`--computeSaturatedProjectionTests`). The
statistic is the difference of the de-biased objective between the main fit and
the composite fit with one free scale per projected bin, `Δq = 2(L − L_sat)`, the
saturated fit started at the main fit's minimum (without the ordinary-likelihood
warm start, so `Δq ≥ 0`). As a composite-likelihood ratio (Kent 1982) it is
asymptotically `Σ_j μ_j χ²₁`, with `μ_j` the eigenvalues of `Ã⁺B̃` at the null
point: `Ã = A_ψψ − A_ψλ A_λλ⁻¹ A_λψ` the profiled curvature of the bin scales ψ
(Schur complement of the bread), `B̃ = P H Pᵀ`, `P = [1, −A_ψλ A_λλ⁻¹]`, the
variance of the profiled score from the meat; p-values by Imhof's inversion
(`weighted_chi2_sf`). Only `A_λλ` is inverted, so a direction in which the scales
are degenerate with the analysis parameters (a common normalization) is not
testable and drops out. Without bin-by-bin stat the meat carries no MC variance,
so for this test the data term's `Σ_b ρ_b J_bJ_bᵀ/V_b` is added. The test is
skipped (p = NaN, with a warning) when a bin-scale direction the data cannot
constrain is not flat for the de-biased objective (`mcstat_projection_check`,
from the data Gauss–Newton forms): a projection that integrates out what
separates the processes lets the scales absorb a change of process composition
that the replicas still feel. Refused for continuous-M (the free scales
open directions without data curvature, along which `−½θᵀMθ` is unbounded), and
with `--noHessian`.

**Impacts.** The traditional and global impacts (parameters and histograms) of a
de-biased fit decompose its curvature covariance and append `mcStatDebias` (the
variance the reported covariance adds, `diag(Σ − C)`) and `mcStat`, the whole
MC-statistical contribution (`binByBinStat` and `mcStatDebias` in quadrature), so
the groups add up to the reported uncertainty. The Gaussian global impacts
propagate the data, constraint and β0 variances through the de-biased estimator,
so the de-biasing changes their data-stat term itself; they get no extra groups.

**Linear χ² of a mapping.** Its residual covariance propagates the data,
constraint and β0 variances through the fit; for a de-biased fit the parameters'
template-noise variance, the positive part of `Σ − Σ_prop`, is added through
`J(·)Jᵀ`. Without it the de-biased minimum, which unlike an ordinary one leaves
a residual component along the fitted directions, read as a zero-variance
direction (χ² 565 instead of 33 on a 60-bin toy). Without bin-by-bin stat the
sandwich itself lacks the MC variance, and so does this term.

**`rabbit_limit.py`.** Gaussian limits use the reported (sandwich) uncertainty;
likelihood limits use the contour at `q_μ,A / factor`, factor = curvature /
reported variance of the parameter or mapping output.

**`--noHessian`.** The covariance rows of the POIs and NOIs come from conjugate
gradient on the bread HVP (`c_i = A⁻¹e_i`; the Gauss–Newton HVP under
`--covMode fisher`, via the same surrogate as §2c). The sandwich block is
`Σ_ij = c_iᵀ H c_j`: one meat HVP per row for the fold methods, none for
continuous-M (`Σ_ij = C_ij + c_iᵀ M c_j`). Identical to the dense path
(`Fitter.cov_block_hessfree`). `--mcStatDebiasCov dataPropagated` is refused.

**Adjusted scans.** Profiling the de-biased objective gives intervals calibrated
to its curvature `A`, not to the sandwich. The scans report the adjusted
composite-likelihood statistic (Pace, Salvan & Sartori 2011): along the
direction `d = ψ − ψ̂`

    W_adj(ψ) = W(ψ) · (dᵀ Σ_ψ⁻¹ d) / (dᵀ C_ψ⁻¹ d)

with `C_ψ`, `Σ_ψ` the curvature and sandwich blocks of the scanned parameters;
for one parameter the factor is the constant `C_ψ/Σ_ψ`. It agrees with the
sandwich Wald statistic to quadratic order while keeping the shape of the profile
along each ray (exactly `dᵀΣ⁻¹d` for a quadratic objective). `--scan` and
`--scan2D` write the adjusted values, and the raw profiles as
`nll_scan_unadjusted_*`; `--contourScan` uses the threshold `cl²/factor`.
`--asymImpacts` (contour-based) is refused under de-biasing, as is
`--externalPostfit` without recomputing the covariance when global or histogram
impacts are requested (the curvature covariance is not stored).

## 5. Validation hooks (port the toy)
- `tests/test_mcstat_{continuous_m,kfold,fit,outputs}.py` (toy builders in
  `tests/mcstat_helpers.py`; one file per topic, so CI can run each in its own
  process): the 2-process / 200-bin near-degenerate toy (and
  smaller ones) as rabbit input tensors; rabbit vs closed-form numpy references for
  continuous-M, the jackknife for any `k` and the k-fold U-statistic (dense and
  sparse), BB-lite composition, and a small coverage ensemble. The long coverage
  study is `tests/mcstat_coverage.py`.
- Invariants (MD §6): `M` independent of `N_MC`; `F−M ≈ F_ch`; sandwich σ ≈ k·curvature.
