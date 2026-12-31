"""MC-stat correlations from an unmasked channel to a masked one (beta variations).

Toy unfolding: the events of a signal MC sample fall into (gen bin g, reco bin i)
response cells, plus gen-level events that are not reconstructed. The reco channel
has the signal and a background, the masked gen channel the gen-level signal yield
N_g, made of the same events. With beta variations a_gi = n_gi * sigma_i / n_i (the
regression of N_g on reco bin i) and subtract_variance=True, the prefit MC-stat
covariance reproduces the true variance of N_g and its true covariance with the
reco bins.
"""

import os

import h5py
import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model

from .test_sparse_fit import make_options

# expected signal events per (gen, reco) cell, ~60% purity, and not reconstructed
CELLS = np.array([[600.0, 200.0, 0.0], [200.0, 600.0, 200.0], [0.0, 200.0, 600.0]])
MISS = np.array([300.0, 300.0, 300.0])
BKG = np.array([100.0, 150.0, 120.0])
WEIGHT = 0.7


def _hist(ax, values, variances):
    h = hist.Hist(ax, storage=hist.storage.Weight())
    h.values()[...] = values
    h.variances()[...] = variances
    return h


def _response_hist(n_gi):
    axg = hist.axis.Regular(3, 0, 3, name="gen")
    axr = hist.axis.Regular(3, 0, 3, name="reco")
    h = hist.Hist(axg, axr, storage=hist.storage.Weight())
    h.values()[...] = n_gi
    # reco overflow, to be dropped (the reco channel has no flow bins)
    h.values(flow=True)[1:-1, -1] = 1e6
    return h


def _write(outdir, subtract_variance=True, n_gi=None, betavar=None):
    n_gi = WEIGHT * CELLS if n_gi is None else n_gi
    n_sig = n_gi.sum(axis=0)  # reco yields, unit-weight-like events of weight WEIGHT
    var_sig = WEIGHT * n_sig  # sum of w^2
    n_gen = n_gi.sum(axis=1) + WEIGHT * MISS
    var_gen = WEIGHT * n_gen

    axr = hist.axis.Regular(3, 0, 3, name="reco")
    axg = hist.axis.Regular(3, 0, 3, name="gen")

    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco")
    writer.add_channel([axg], "gen", masked=True)
    writer.add_data(_hist(axr, n_sig + BKG, n_sig + BKG), "reco")
    writer.add_process(_hist(axr, n_sig, var_sig), "sig", "reco", signal=True)
    writer.add_process(_hist(axr, BKG, BKG), "bkg", "reco")
    writer.add_process(_hist(axg, n_gen, var_gen), "sig", "gen", signal=True)

    if betavar is None:
        betavar = n_gi * (np.sqrt(var_sig) / n_sig)[None, :]
    writer.add_beta_variations(
        _response_hist(betavar),
        "sig",
        source_channel="reco",
        dest_channel="gen",
        subtract_variance=subtract_variance,
    )
    writer.write(outfolder=outdir, outfilename="betavar")
    return os.path.join(outdir, "betavar.hdf5"), n_gi, var_gen


def _prefit_mcstat_cov(filename, **options):
    indata = inputdata.FitInputData(filename)
    model = load_model("Mu", indata)
    f = fitter.Fitter(
        indata,
        model,
        make_options(binByBinStatMode="full", **options),
    )
    f.set_nobs(indata.data_obs)
    # keep only the MC-stat part of the prefit uncertainty
    f.cov.assign(tf.zeros_like(f.cov))
    exp, _, cov, *_ = f.expected_with_variance(
        lambda params, observables: observables, profile=False, compute_cov=True
    )
    return exp.numpy(), cov.numpy()


@pytest.mark.parametrize("stat_type", ["gamma", "normal-multiplicative"])
def test_prefit_covariance_matches_the_toy(tmp_path, stat_type):
    filename, n_gi, var_gen = _write(str(tmp_path))
    exp, cov = _prefit_mcstat_cov(filename, binByBinStatType=stat_type)

    # bins: reco 0-2, then the masked gen bins 3-5
    np.testing.assert_allclose(exp[3:], n_gi.sum(axis=1) + WEIGHT * MISS)
    # the total variance of the gen-level yields is preserved
    np.testing.assert_allclose(np.diag(cov)[3:], var_gen, rtol=1e-10)
    # Cov(N_g, n_i) = sum of w^2 of the cell (g, i)
    np.testing.assert_allclose(cov[3:, :3], WEIGHT * n_gi, rtol=1e-10, atol=1e-9)
    # reco bins: signal and background MC stat, uncorrelated
    np.testing.assert_allclose(
        np.diag(cov)[:3], WEIGHT * n_gi.sum(axis=0) + BKG, rtol=1e-10
    )


def test_without_subtraction_the_variance_is_double_counted(tmp_path):
    filename, n_gi, var_gen = _write(str(tmp_path), subtract_variance=False)
    _, cov = _prefit_mcstat_cov(filename, binByBinStatType="gamma")
    betavar = n_gi * np.sqrt(WEIGHT / n_gi.sum(axis=0))[None, :]
    np.testing.assert_allclose(
        np.diag(cov)[3:], var_gen + np.sum(betavar**2, axis=1), rtol=1e-10
    )


def test_variance_is_clipped_at_zero(tmp_path):
    # variations larger than the gen-level variance (e.g. inconsistent weights)
    n_gi = WEIGHT * CELLS
    betavar = 3.0 * n_gi * np.sqrt(WEIGHT / n_gi.sum(axis=0))[None, :]
    filename, _, _ = _write(str(tmp_path), betavar=betavar)
    indata = inputdata.FitInputData(filename)
    np.testing.assert_array_equal(indata.sumw2.numpy()[3:, 0], 0.0)


@pytest.mark.parametrize(
    "mode,stat_type",
    [("lite", "gamma"), ("full", "normal-additive")],
)
def test_unsupported_modes_raise(tmp_path, mode, stat_type):
    filename, _, _ = _write(str(tmp_path))
    indata = inputdata.FitInputData(filename)
    model = load_model("Mu", indata)
    with pytest.raises(ValueError, match="beta variations"):
        fitter.Fitter(
            indata,
            model,
            make_options(binByBinStatMode=mode, binByBinStatType=stat_type),
        )


def test_non_finite_variations_raise(tmp_path):
    n_gi = WEIGHT * CELLS
    betavar = n_gi.copy()
    betavar[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="NaN or Inf"):
        _write(str(tmp_path), betavar=betavar)


def test_adding_twice_raises(tmp_path):
    axr = hist.axis.Regular(3, 0, 3, name="reco")
    axg = hist.axis.Regular(3, 0, 3, name="gen")
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco")
    writer.add_channel([axg], "gen", masked=True)
    writer.add_process(_hist(axr, BKG, BKG), "sig", "reco", signal=True)
    writer.add_process(_hist(axg, BKG, BKG), "sig", "gen", signal=True)
    h = _response_hist(np.ones((3, 3)))
    writer.add_beta_variations(h, "sig", source_channel="reco", dest_channel="gen")
    with pytest.raises(RuntimeError, match="already added"):
        writer.add_beta_variations(h, "sig", source_channel="reco", dest_channel="gen")


def test_coinciding_bins_leave_no_variance_without_a_warning(tmp_path, monkeypatch):
    """Gen and reco bins coincide (diagonal response, h = sqrt(sumw2)): the beta
    variations carry the full variance, and round-off neither leaves a remaining
    variance nor triggers the warning."""
    nb = 40
    rng = np.random.default_rng(3)
    sumw2 = rng.uniform(1.0, 1e4, nb) * np.pi
    axr = hist.axis.Regular(nb, 0, nb, name="reco")
    axg = hist.axis.Regular(nb, 0, nb, name="gen")
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco")
    writer.add_channel([axg], "gen", masked=True)
    writer.add_process(_hist(axr, sumw2, sumw2), "sig", "reco", signal=True)
    writer.add_process(_hist(axg, sumw2, sumw2), "sig", "gen", signal=True)
    h = hist.Hist(axg, axr)
    h.values()[...] = np.diag(np.sqrt(sumw2))

    def fail(msg, *args, **kwargs):
        raise AssertionError(msg)

    monkeypatch.setattr(tensorwriter.logger, "warning", fail)
    writer.add_beta_variations(
        h, "sig", source_channel="reco", dest_channel="gen", subtract_variance=True
    )
    np.testing.assert_array_equal(writer.dict_sumw2["gen"]["sig"], 0.0)


def test_destination_flow_bins_are_kept(tmp_path):
    """A destination channel with flow keeps the rows of its underflow and
    overflow bins, the source flow bins are dropped, and the variance is
    subtracted in the flow bins too."""
    axr = hist.axis.Regular(3, 0, 3, name="reco")
    axg = hist.axis.Regular(3, 0, 3, name="gen")
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco")
    writer.add_channel([axg], "gen", masked=True, flow=True)
    writer.add_process(_hist(axr, BKG, BKG), "sig", "reco", signal=True)
    hg = hist.Hist(axg, storage=hist.storage.Weight())
    hg.values(flow=True)[...] = 100.0
    hg.variances(flow=True)[...] = 100.0
    writer.add_process(hg, "sig", "gen", signal=True)
    h = hist.Hist(axg, axr)
    rows = 0.5 * np.arange(1.0, 6.0)[:, None] * np.array([1.0, 2.0, 3.0])[None, :]
    h.values(flow=True)[:, 1:-1] = rows
    h.values(flow=True)[:, -1] = 1e6  # reco overflow, dropped
    h.values(flow=True)[:, 0] = 1e6  # reco underflow, dropped
    writer.add_beta_variations(
        h, "sig", source_channel="reco", dest_channel="gen", subtract_variance=True
    )
    np.testing.assert_array_equal(
        writer.dict_beta_variations["gen"]["reco"]["sig"], rows
    )
    np.testing.assert_allclose(
        writer.dict_sumw2["gen"]["sig"], 100.0 - np.sum(rows**2, axis=1)
    )


def _two_channel_writer(source_masked=False):
    axr = hist.axis.Regular(3, 0, 3, name="reco")
    axg = hist.axis.Regular(3, 0, 3, name="gen")
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco", masked=source_masked)
    writer.add_channel([axg], "gen", masked=True)
    writer.add_process(_hist(axr, BKG, BKG), "sig", "reco", signal=True)
    writer.add_process(_hist(axg, BKG, BKG), "sig", "gen", signal=True)
    return writer


def test_masked_source_raises():
    writer = _two_channel_writer(source_masked=True)
    with pytest.raises(RuntimeError, match="unmasked source channel"):
        writer.add_beta_variations(
            _response_hist(np.ones((3, 3))),
            "sig",
            source_channel="reco",
            dest_channel="gen",
        )


def test_source_bin_count_mismatch_raises():
    writer = _two_channel_writer()
    h = hist.Hist(
        hist.axis.Regular(3, 0, 3, name="gen"), hist.axis.Regular(4, 0, 4, name="reco")
    )
    h.values()[...] = 1.0
    with pytest.raises(RuntimeError, match="source bins"):
        writer.add_beta_variations(h, "sig", source_channel="reco", dest_channel="gen")


def test_beta_bin_shapes_checked_before_flattening():
    writer = _two_channel_writer()
    h = hist.Hist(
        hist.axis.Regular(1, 0, 1, name="gen"), hist.axis.Regular(9, 0, 9, name="reco")
    )
    with pytest.raises(RuntimeError, match="destination bins"):
        writer.add_beta_variations(h, "sig", source_channel="reco", dest_channel="gen")


def test_missing_source_process_raises(tmp_path):
    writer = _two_channel_writer()
    writer.add_data(_hist(writer.channels["reco"]["axes"][0], BKG, BKG), "reco")
    writer.add_process(_hist(writer.channels["gen"]["axes"][0], BKG, BKG), "bkg", "gen")
    writer.add_beta_variations(_response_hist(CELLS), "bkg", "reco", "gen")
    with pytest.raises(RuntimeError, match="source channel reco"):
        writer.write(outfolder=str(tmp_path), outfilename="missing")


@pytest.mark.parametrize("indices", [[-1], [2], [0, 0], [0.5], [[0]], []])
def test_invalid_beta_process_map_raises(tmp_path, indices):
    filename, _, _ = _write(str(tmp_path))
    with h5py.File(filename, "r+") as f:
        del f["hbetavariationsprocs"]
        f["hbetavariationsprocs"] = indices
    with pytest.raises(ValueError, match="hbetavariationsprocs"):
        inputdata.FitInputData(filename)


@pytest.mark.parametrize("missing", ["hbetavariations", "hbetavariationsprocs"])
def test_incomplete_compact_beta_layout_raises(tmp_path, missing):
    filename, _, _ = _write(str(tmp_path))
    with h5py.File(filename, "r+") as f:
        del f[missing]
    with pytest.raises(ValueError, match="hbetavariations"):
        inputdata.FitInputData(filename)


def test_inconsistent_beta_process_count_raises(tmp_path):
    filename, _, _ = _write(str(tmp_path))
    with h5py.File(filename, "r+") as f:
        del f["hbetavariationsprocs"]
        f["hbetavariationsprocs"] = [0, 1]
    with pytest.raises(ValueError, match="hbetavariations has shape"):
        inputdata.FitInputData(filename)


def test_beta_variations_require_single_device(tmp_path):
    filename, _, _ = _write(str(tmp_path))
    indata = inputdata.FitInputData(filename, host_memory=True)
    options = make_options(
        nDevices=2, binByBinStatMode="full", binByBinStatType="gamma"
    )
    with pytest.raises(NotImplementedError, match="--nDevices 1"):
        fitter.make_fitter(indata, load_model("Mu", indata), options)


def test_only_masked_bins_and_affected_processes_are_stored(tmp_path):
    """Two source and two masked channels, variations for processes 0 and 2:
    the compact tensor gives the same yields and covariance as the full
    [nbinsfull, nbins, nproc] one of older files."""
    axr = hist.axis.Regular(3, 0, 3, name="reco")
    axf = hist.axis.Regular(2, 0, 2, name="fail")
    axg = hist.axis.Regular(3, 0, 3, name="gen")
    axo = hist.axis.Regular(1, 0, 1, name="other")
    n_gi = WEIGHT * CELLS
    n_gf = WEIGHT * np.array([[50.0, 10.0], [20.0, 30.0], [5.0, 60.0]])
    n_i, n_f = n_gi.sum(axis=0), n_gf.sum(axis=0)
    n_gen = n_gi.sum(axis=1) + n_gf.sum(axis=1) + WEIGHT * MISS

    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco")
    writer.add_channel([axo], "other", masked=True)
    writer.add_channel([axg], "gen", masked=True)
    writer.add_channel([axf], "fail")
    for name in ["abkg", "zbkg"]:
        writer.add_process(_hist(axr, BKG, BKG), name, "reco")
        writer.add_process(_hist(axf, BKG[:2], BKG[:2]), name, "fail")
    writer.add_process(_hist(axr, n_i, WEIGHT * n_i), "sig", "reco", signal=True)
    writer.add_process(_hist(axf, n_f, WEIGHT * n_f), "sig", "fail", signal=True)
    writer.add_process(_hist(axg, n_gen, WEIGHT * n_gen), "sig", "gen", signal=True)
    writer.add_process(_hist(axo, [10.0], [1.0]), "abkg", "other")
    writer.add_process(_hist(axo, [5.0], [1.0]), "zbkg", "other")
    other_response = hist.Hist(axo, axr)
    other_response.values()[...] = [[0.2, 0.5, 0.0]]
    writer.add_beta_variations(
        other_response, "zbkg", "reco", "other", subtract_variance=True
    )
    writer.add_data(_hist(axr, n_i + 2 * BKG, n_i + 2 * BKG), "reco")
    writer.add_data(_hist(axf, n_f + 2 * BKG[:2], n_f + 2 * BKG[:2]), "fail")
    for ax, n, source in [(axr, n_gi, "reco"), (axf, n_gf, "fail")]:
        h = hist.Hist(axg, ax)
        h.values()[...] = n * np.sqrt(WEIGHT / n.sum(axis=0))[None, :]
        writer.add_beta_variations(
            h, "sig", source_channel=source, dest_channel="gen", subtract_variance=True
        )
    writer.write(outfolder=str(tmp_path), outfilename="compact")
    filename = str(tmp_path / "compact.hdf5")

    indata = inputdata.FitInputData(filename)
    assert indata.betavar.shape == (indata.nbinsmasked, indata.nbins, 2)
    np.testing.assert_array_equal(indata.betavar_procs, [0, 2])
    assert [indata.procs[i] for i in indata.betavar_procs] == [b"sig", b"zbkg"]

    exp, cov = _prefit_mcstat_cov(filename, binByBinStatType="gamma")
    offsets, start = {}, 0
    for name, info in indata.channel_info.items():
        nb = int(np.prod([len(a) for a in info["axes"]]))
        offsets[name] = slice(start, start + nb)
        start += nb
    gen = offsets["gen"]
    np.testing.assert_allclose(exp[gen], n_gen)
    np.testing.assert_allclose(np.diag(cov)[gen], WEIGHT * n_gen, rtol=1e-10)
    for source, n in [("reco", n_gi), ("fail", n_gf)]:
        np.testing.assert_allclose(cov[gen, offsets[source]], WEIGHT * n, rtol=1e-10)
    np.testing.assert_allclose(cov[gen, offsets["other"]], 0.0, atol=1e-9)
    np.testing.assert_allclose(
        cov[offsets["other"], offsets["reco"]],
        other_response.values() * np.sqrt(BKG),
        atol=1e-9,
    )
    np.testing.assert_allclose(cov[offsets["other"], offsets["fail"]], 0.0, atol=1e-9)
    np.testing.assert_allclose(np.diag(cov)[offsets["other"]], [2.0], rtol=1e-10)

    # the same card in the layout of older files
    old = str(tmp_path / "old.hdf5")
    full = np.zeros((indata.nbinsfull, indata.nbins, indata.nproc))
    full[indata.nbins :, :, indata.betavar_procs] = indata.betavar.numpy()
    with h5py.File(filename) as fin, h5py.File(old, "w") as fout:
        for key in fin:
            if not key.startswith("hbetavariations"):
                fin.copy(key, fout)
        for key, value in fin.attrs.items():
            fout.attrs[key] = value
        responses = fout.create_dataset("hbetavariations", data=full.ravel())
        responses.attrs["original_shape"] = full.shape
    exp_old, cov_old = _prefit_mcstat_cov(old, binByBinStatType="gamma")
    np.testing.assert_allclose(exp_old, exp, rtol=1e-12)
    np.testing.assert_allclose(cov_old, cov, rtol=1e-12, atol=1e-9)
