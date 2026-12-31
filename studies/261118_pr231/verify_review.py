"""Numeric checks of the review points on WMass/rabbit#231 (Sitian, 2026-11-17).

Run from a rabbit checkout with PYTHONPATH=<rabbit>:<rabbit>/tests:<wums>.
"""

import os
import sys
import tempfile

import hist
import numpy as np

from rabbit import fitter, inputdata
from rabbit.param_models import helpers as ph
from rabbit.tensorwriter import TensorWriter
from tests.mcstat_helpers import _driver, _fold_hist, _hist1d, _write

np.set_printoptions(precision=4, suppress=True, linewidth=120)
TMP = tempfile.mkdtemp(prefix="pr231_")
DRIVER = _driver()


def fold_fitter(fn, *extra, minimize=False):
    options = DRIVER.make_parser().parse_args(
        [str(fn), "-o", TMP, "-t", "0", "--mcStatDebias", "kfold"] + list(extra)
    )
    indata = inputdata.FitInputData(str(fn), None)
    pm = ph.load_models([["Mu"]], indata, **vars(options))
    f = fitter.Fitter(indata, pm, options, do_blinding=False)
    f.defaultassign()
    f.set_nobs(indata.data_obs)
    if minimize:
        f.minimize()
    return f


def set_param(f, name, value):
    names = [p.decode() if isinstance(p, bytes) else str(p) for p in f.parms]
    x = f.x.numpy()
    x[names.index(name)] = value
    f.x.assign(x)


def procs_of(f):
    return [p.decode() if isinstance(p, bytes) else str(p) for p in f.indata.procs]


def fold_hist_w(ax, values, variances):
    k = values.shape[0]
    axf = hist.axis.IntCategory(list(range(k)), name="mcfold")
    h = hist.Hist(ax, axf, storage=hist.storage.Weight())
    h.view()["value"] = values.T
    h.view()["variance"] = variances.T
    return h


# ---------------------------------------------------------------------------
print("=" * 80)
print("Point 1: protections with additive (normal) systematics")
nb, k = 3, 2
ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
folds = np.full((k, nb), 50.0)
tw = TensorWriter(systematic_type="normal")
tw.add_channel([ax], "ch0")
tw.add_data(_hist1d(ax, folds.sum(0)), "ch0")
tw.add_process(_fold_hist(ax, folds), "sig", "ch0", signal=True, fold_axis="mcfold")
# folded additive shift: +2 per fold, +4 in total, no fold noise at all
tw.add_systematic(_fold_hist(ax, folds + 2.0), "shift", "sig", "ch0", fold_axis="mcfold")
# a shared (unfolded) additive shift of +4 on the same process
tw.add_systematic(_hist1d(ax, folds.sum(0) + 4.0), "shared", "sig", "ch0")
fn = _write(tw, TMP, "p1_normal.hdf5")
for label, extra in (
    ("no protection", ()),
    ("--mcStatFoldMinKstat 1000", ("--mcStatFoldMinKstat", "1000")),
    ("--mcStatFoldMaxDeviation 0.1", ("--mcStatFoldMaxDeviation", "0.1")),
):
    f = fold_fitter(fn, *extra)
    for syst in ("shift", "shared"):
        set_param(f, "shift", 0.0)
        set_param(f, "shared", 0.0)
        set_param(f, syst, 1.0)
        halves = np.asarray(f._compute_fold_yields(halves=True))
        full = np.asarray(f._compute_yields_noBBB(full=False)[0])
        print(
            f"  {label:30s} {syst:6s} theta=1: halves {halves[:, 0]}, full {full[0]:.1f}"
        )
    if f.mcstat_fold_shared_templates is not None:
        print(f"    shared-logk flags: {np.asarray(f.mcstat_fold_shared_templates)[:nb, 0]}")

# ---------------------------------------------------------------------------
print("=" * 80)
print("Point 2: --mcStatFoldMinKstat on a process without folds")
nb, k = 4, 3
ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
rng = np.random.default_rng(11)
sig = rng.poisson(400.0, size=(k, nb)).astype(float)
bkg = np.array([2.0, 1.0, 2.0, 1.0])  # few unit-weight events, no fold axis
data = sig.sum(0) + bkg + np.array([10.0, -8.0, 5.0, -3.0])
tw = TensorWriter()
tw.add_channel([ax], "ch0")
tw.add_data(_hist1d(ax, data), "ch0")
tw.add_process(_fold_hist(ax, sig), "sig", "ch0", signal=True, fold_axis="mcfold")
tw.add_process(_hist1d(ax, bkg), "bkg", "ch0", signal=True)
fn = _write(tw, TMP, "p2_unfolded.hdf5")
res = {}
for kmin in ("0", "3"):
    f = fold_fitter(fn, "--mcStatFoldMinKstat", kmin, minimize=True)
    ib = procs_of(f).index("bkg")
    sw2f = np.asarray(f.indata.sumw2_folds)[:, :nb, ib]
    _, _, h = f.loss_val_grad_hess()
    cov = np.asarray(f.cov_twohalf_sandwich(h))
    res[kmin] = (f.x.numpy().copy(), cov)
    flags = f.mcstat_fold_optout_templates
    print(
        f"  kmin {kmin}: bkg sumw2_folds fold0 {sw2f[0]}, opt-out flags bkg "
        f"{None if flags is None else np.asarray(flags)[:nb, ib]}"
    )
print(f"  x (kmin 0) {res['0'][0]}  x (kmin 3) {res['3'][0]}")
print(f"  sandwich sigma kmin 0: {np.sqrt(np.diag(res['0'][1]))}")
print(f"  sandwich sigma kmin 3: {np.sqrt(np.diag(res['3'][1]))}")

# ---------------------------------------------------------------------------
print("=" * 80)
print("Point 3: writer's mcstat_fold_min_kstat default")
nb, k = 1, 2
ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
for kmin in (3.0, 0.0):
    tw = TensorWriter(mcstat_fold_min_kstat=kmin)
    tw.add_channel([ax], "ch0")
    tw.add_data(_hist1d(ax, np.array([2.0])), "ch0")
    tw.add_process(
        _fold_hist(ax, np.array([[1.0], [1.0]])), "sig", "ch0", fold_axis="mcfold"
    )
    tw.add_systematic(
        _fold_hist(ax, np.array([[2.0], [1.0]])), "up", "sig", "ch0", fold_axis="mcfold"
    )
    fn = _write(tw, TMP, f"p3_kmin{kmin}.hdf5")
    f = fold_fitter(fn)
    set_param(f, "up", 1.0)
    halves = np.asarray(f._compute_fold_yields(halves=True))
    print(f"  writer kmin {kmin}: halves at theta=1 {halves[:, 0]}")

# ---------------------------------------------------------------------------
print("=" * 80)
print("Point 4: deviation norm of asymmetric folded systematics")
nb, k = 1, 2
ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
N = 1000.0
nom = np.array([[N], [N]])
tw = TensorWriter()
tw.add_channel([ax], "ch0")
tw.add_data(_hist1d(ax, nom.sum(0)), "ch0")
tw.add_process(_fold_hist(ax, nom), "sig", "ch0", signal=True, fold_axis="mcfold")
up = np.array([[N * np.exp(0.12)], [N * np.exp(-0.12)]])
tw.add_systematic(
    [_fold_hist(ax, up), _fold_hist(ax, nom)],
    "asym",
    "sig",
    "ch0",
    fold_axis="mcfold",
    mirror=False,
    symmetrize=None,
)
fn = _write(tw, TMP, "p4_asym.hdf5")
f = fold_fitter(fn, "--mcStatFoldMaxDeviation", "0.1")
print(f"  shared flags at tau 0.1: {np.asarray(f.mcstat_fold_shared_templates)[:nb]}")
lf = np.asarray(f.logk_folds)[:, 0, 0]  # [k, 2, nsyst]
lk = np.asarray(f.indata.logk)[0, 0]  # [2, nsyst]
d = lf - lk[None]
print(f"  logk_folds - logk per fold (avg, halfdiff): {d[:, :, 0]}")
print(f"  L2 norm per fold: {np.sqrt((d**2).sum(axis=(1, 2)))}")
print(f"  L1-per-syst norm per fold: {np.abs(d).sum(axis=1)[:, 0]}")
for th in (1.0, -1.0, 2.0):
    set_param(f, "asym", th)
    _, nf = f._compute_fold_yields(halves=False, return_norm=True)
    _, nfull = f._compute_yields_noBBB(full=False, compute_norm=True)
    E_f = np.log(np.asarray(nf)[:, 0, 0] / nom[:, 0])
    E = np.log(np.asarray(nfull)[0, 0] / nom.sum())
    print(f"  theta {th:+.0f}: fold exponent deviation E_f - E = {E_f - E}")

# ---------------------------------------------------------------------------
print("=" * 80)
print("Point 5: log terms unbounded below when a half's prediction vanishes")
nb, k = 1, 2
ax = hist.axis.Regular(nb, 0.0, 1.0, name="x")
tw = TensorWriter()
tw.add_channel([ax], "ch0")
tw.add_data(_hist1d(ax, np.array([200.0])), "ch0")
tw.add_process(
    _fold_hist(ax, np.array([[100.0], [0.0]])), "p1", "ch0", signal=True, fold_axis="mcfold"
)
tw.add_process(
    _fold_hist(ax, np.array([[0.0], [100.0]])), "p2", "ch0", signal=True, fold_axis="mcfold"
)
fn = _write(tw, TMP, "p5_halves.hdf5")
for args in ((), ("--mcStatFoldBound", "0.5")):
    f = fold_fitter(fn, "--noBinByBinStat", *args)
    vals = []
    for r in (1.0, 1e-2, 1e-4, 1e-8):
        set_param(f, "p2", r)
        vals.append(float(f.loss_val_grad()[0]))
    print(f"  {args or 'no bound'}: loss at p2 = 1, 1e-2, 1e-4, 1e-8: {np.array(vals)}")

print("done", TMP)
