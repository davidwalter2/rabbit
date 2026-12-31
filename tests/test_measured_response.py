"""A measured luminosity scales both background and fitted signal response."""

import h5py
import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, tensorwriter
from rabbit.debugdata import FitDebugData
from rabbit.direct_hessian import can_use_direct_hessian
from rabbit.impacts.asym_impacts import asymmetric_nuisance_mask
from rabbit.param_models.helpers import load_model
from tests.mcstat_helpers import _fold_fitter, _fold_hist, _set_param, leave_one_out
from tests.test_sparse_fit import make_options


@pytest.mark.parametrize("sparse", [False, True])
def test_exposure_and_response_product(tmp_path, sparse):
    axis = hist.axis.Integer(0, 1, name="bin", underflow=False, overflow=False)
    w = tensorwriter.TensorWriter(systematic_type="normal", sparse=sparse)
    for channel in ("reco", "gen"):
        w.add_channel([axis], channel, masked=channel == "gen")
        w.add_process(
            np.array([20.0]),
            "S",
            channel,
            variances=np.array([4.0 if channel == "reco" else 0.0]),
        )
        w.add_systematic(
            np.array([3.0]), "H", "S", channel, as_difference=True, constrained=False
        )
    w.add_data(np.array([26.0]), "reco")
    w.add_process(np.array([6.0]), "B", "reco", variances=np.array([2.0]))
    w.add_systematic(
        [np.array([4.0]), np.array([-2.0])],
        "prefire",
        "S",
        "reco",
        as_difference=True,
        symmetrize=None,
    )
    w.book_systematic("lumi")
    w.write(str(tmp_path), "card.hdf5")
    path = tmp_path / "card.hdf5"
    with h5py.File(path, "r+") as f:
        g = f.create_group("hmeasured_response")
        g.attrs.update(exposure_parameter="lumi", exposure_up=1.012)
        source = g.create_group("S")
        source["linear"] = [b"H"]
        source["shape"] = [b"prefire"]
        source["derivatives"] = np.array([[[0.6, 0.2]]])
    data = inputdata.FitInputData(path)
    fit = fitter.Fitter(
        data, load_model("Mu", data), make_options(binByBinStatType="gamma")
    )
    names = data.systs.astype(str).tolist()
    params = np.zeros((len(names), 2))
    for key, v in {"H": [2, -1], "prefire": [1, -1], "lumi": [-1, 1]}.items():
        params[names.index(key)] = v
    with tf.GradientTape() as tape:
        x = tf.constant(params)
        tape.watch(x)
        total, detail = fit._compute_yields_noBBB_batched(x, full=True)
        scalar = total[0, 0]
    gradient = tape.gradient(scalar, x).numpy()
    # Reco times the luminosity factor, generator in pb.
    expected_signal = [
        (20 + 6 + 4 + 2 * 0.8) / 1.012,
        (20 - 3 - 2 + (-1) * (-0.4)) * 1.012,
    ]
    expected_background = np.array([6 / 1.012, 6 * 1.012])
    np.testing.assert_allclose(
        detail[0, data.procs.astype(str).tolist().index("S")], expected_signal
    )
    np.testing.assert_allclose(total, [expected_signal + expected_background, [26, 17]])
    np.testing.assert_allclose(gradient[names.index("H"), 0], (3 + 0.8) / 1.012)
    np.testing.assert_allclose(
        gradient[names.index("lumi"), 0], np.log(1.012) * total[0, 0]
    )
    random = np.random.default_rng(291).uniform(-1.5, 1.5, (len(names), 11))
    hel, pref, lum = (random[names.index(name)] for name in ("H", "prefire", "lumi"))
    t = 2 * pref
    smooth = np.clip(t * (t * t * (3 * t * t - 10) + 15) / 8, -1, 1)
    signal = 20 + 3 * hel + (3 + smooth) * pref + hel * (0.6 + 0.2 * smooth) * pref
    expected = np.array([(signal + 6) * 1.012**lum, 20 + 3 * hel])
    total, _ = fit._compute_yields_noBBB_batched(tf.constant(random), full=True)
    np.testing.assert_allclose(total, expected, rtol=1e-13)
    # With the truth shifted by H=2, test the actual profiled BB-lite
    # likelihood curvature on Asimov data and propagate to the masked cross
    # section. Its statistical variance uses the nominal effective MC count.
    at = np.zeros(len(names))
    at[names.index("H")] = 2.0
    x = tf.constant(at)
    fit.set_nobs(tf.constant([32.0], tf.float64))
    with tf.GradientTape(persistent=True) as outer:
        outer.watch(x)
        with tf.GradientTape() as inner:
            inner.watch(x)
            nll = fit._compute_nll_batched(x[:, None])[0]
        g = inner.gradient(nll, x)
    # TensorFlow's sparse matmul gradient does not support pfor vectorization.
    hessian = outer.jacobian(g, x, experimental_use_pfor=False)
    var_h = np.linalg.inv(hessian.numpy())[names.index("H"), names.index("H")]
    variance_masked = (
        32 + 32**2 * 6 / 26**2 + (3 + 0.6 * 2) ** 2 + (32 * np.log(1.012)) ** 2
    )
    np.testing.assert_allclose(3**2 * var_h, variance_masked, rtol=1e-7)


def _response_card(tmp_path, k=0, sparse=False, split=False, exposure_only=False):
    # Unequal folds and shared response products. In the split case H has
    # its own per-replica variation, independent of the mixed derivative.
    axis = hist.axis.Integer(0, 3, name="x", flow=False)
    w = tensorwriter.TensorWriter(systematic_type="normal", sparse=sparse)
    w.add_channel([axis], "reco")
    w.add_channel([axis], "gen", masked=True)
    nominal = np.arange(3 * (k or 1), dtype=float).reshape(-1, 3) + 20
    w.add_data(nominal.sum(0) + 5, "reco")
    if k:
        w.add_process(_fold_hist(axis, nominal), "S", "reco", fold_axis="mcfold")
    else:
        w.add_process(nominal[0], "S", "reco", signal=True)
    w.add_process(np.full(3, 5.0), "B", "reco")
    w.add_process(np.full(3, 9.0), "S", "gen", signal=not k)
    w.add_systematic(np.ones(3), "H", "S", "gen", as_difference=True)
    if split:
        w.add_systematic(
            _fold_hist(axis, nominal * 1.1), "H", "S", "reco", fold_axis="mcfold"
        )
    else:
        w.add_systematic(np.ones(3), "H", "S", "reco", as_difference=True)
    if not exposure_only:
        w.add_systematic(
            [np.full(3, 4.0), np.full(3, -2.0)],
            "shape",
            "S",
            "reco",
            as_difference=True,
            symmetrize=None,
        )
    w.book_systematic("lumi")
    w.write(str(tmp_path), "response.hdf5")
    path = tmp_path / "response.hdf5"
    with h5py.File(path, "r+") as card:
        g = card.create_group("hmeasured_response")
        g.attrs.update(exposure_parameter="lumi", exposure_up=1.05)
        if not exposure_only:
            p = g.create_group("S")
            p["linear"] = [b"H"]
            p["shape"] = [b"shape"]
            p["derivatives"] = np.arange(6, dtype=float).reshape(3, 1, 2) / 10
    return path, nominal


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_shared_response_on_replicas(tmp_path, k, sparse, split):
    path, folds = _response_card(tmp_path, k, sparse, split)
    f = _fold_fitter(path, tmp_path)
    for name, val in [("lumi", 1.0), ("shape", 1.0), ("H", 2.0)]:
        _set_param(f, name, val)
    nominal = leave_one_out(folds) * k / (k - 1)
    slope = 0.1 * nominal if split else 1.0
    signal = nominal + 2 * slope + 4 + 2 * np.array([0.1, 0.5, 0.9])
    expected = (signal + 5) * 1.05
    total, detail = f._compute_replica_yields(full=True, return_norm=True)
    np.testing.assert_allclose(total[:, :3], expected)
    np.testing.assert_allclose(total[:, 3:], 11.0)
    np.testing.assert_allclose(detail.numpy().sum(-1), total)
    np.testing.assert_allclose(f._compute_replica_yields(), expected)
    np.testing.assert_allclose(
        f._compute_replica_yields(return_norm=True)[1], detail[:, :3]
    )
    np.testing.assert_allclose(total.numpy().mean(0), f._compute_yields_noBBB()[0])


def test_empty_response_is_a_noop(tmp_path):
    path, _ = _response_card(tmp_path, exposure_only=True)
    with h5py.File(path, "r+") as card:
        card["hmeasured_response"].attrs.clear()
    assert inputdata.FitInputData(path).measured_response is None


@pytest.mark.parametrize("model", ["Ones", "Mu"])
def test_response_shards_and_curvature(tmp_path, model):
    path, _ = _response_card(tmp_path)
    results = []
    for n in (1, 2):
        data = inputdata.FitInputData(path, host_memory=n > 1)
        fit = fitter.make_fitter(
            data,
            load_model(
                model, data, **({"expectSignal": [("S", 2.0)]} if model == "Mu" else {})
            ),
            make_options(nDevices=n, noBinByBinStat=True),
            do_blinding=False,
        )
        assert not can_use_direct_hessian(fit)
        fit.set_nobs(data.data_obs)
        for name, val in [("H", 0.5), ("shape", -0.25), ("lumi", 0.3)]:
            _set_param(fit, name, val)
        results.append(fit.loss_val_grad_hess())
    for reference, sharded in zip(*results):
        np.testing.assert_allclose(sharded, reference, atol=1e-10, rtol=1e-10)


def test_exposure_only(tmp_path):
    path, nominal = _response_card(tmp_path, exposure_only=True)
    data = inputdata.FitInputData(path)
    f = fitter.Fitter(
        data,
        load_model("Ones", data),
        make_options(chisqFit=True, noBinByBinStat=True),
        do_blinding=False,
    )
    with pytest.raises(NotImplementedError, match="measured responses"):
        FitDebugData(data)
    assert data.symmetric_tensor and not f.is_linear
    _set_param(f, "lumi", -1)
    total, detail = f._compute_yields_noBBB()
    np.testing.assert_allclose(total[:3], (nominal[0] + 5) / 1.05)
    np.testing.assert_allclose(total[3:], 9.0)
    np.testing.assert_allclose(tf.reduce_sum(detail, axis=1), total)


@pytest.mark.parametrize(
    "bad", ["exposure", "parameter", "names", "process", "shape", "nan"]
)
def test_invalid_response(tmp_path, bad):
    path, _ = _response_card(tmp_path)
    with h5py.File(path, "r+") as card:
        group = card["hmeasured_response"]
        p = group["S"]
        if bad == "exposure":
            del group.attrs["exposure_up"]
        elif bad == "parameter":
            group.attrs["exposure_parameter"] = "unknown"
        elif bad == "names":
            del p["linear"]
            p["linear"] = [b"H", b"H"]
        elif bad == "process":
            group.move("S", "bad")
        elif bad == "shape":
            del p["derivatives"]
            p["derivatives"] = np.ones((3, 1, 1))
        else:
            p["derivatives"][0, 0, 0] = np.nan
    with pytest.raises(
        ValueError, match="exposure|Duplicate|process|dimensions|Non-finite"
    ):
        inputdata.FitInputData(path)


@pytest.mark.parametrize("sparse", [False, True])
def test_reference_normalization(tmp_path, sparse):
    path, nominal = _response_card(tmp_path, sparse=sparse)
    data = inputdata.FitInputData(path)
    model = load_model("Mu", data, expectSignal=[("S", 2.0)])
    fit = fitter.Fitter(
        data, model, make_options(noBinByBinStat=True), do_blinding=False
    )
    _set_param(fit, "H", 2.0)
    _set_param(fit, "shape", 1.0)
    total, detail = fit._compute_yields_noBBB()
    expected = 2 * (nominal[0] + 2 + 4 + 2 * np.array([0.1, 0.5, 0.9])) + 5
    np.testing.assert_allclose(total[:3], expected)
    np.testing.assert_allclose(total[3:], 22.0)
    np.testing.assert_allclose(tf.reduce_sum(detail, axis=1), total)
    lean, unused = fit._compute_yields_noBBB(compute_norm=False)
    assert unused is None
    np.testing.assert_allclose(lean, total)


@pytest.mark.parametrize("sparse", [False, True])
def test_asymmetric_product_mask(tmp_path, sparse):
    path, _ = _response_card(tmp_path, sparse=sparse)
    data = inputdata.FitInputData(path)
    # Isolate asymmetry in the product by suppressing the ordinary halfdiff.
    if sparse:
        data.logk = tf.SparseTensor(
            data.logk.indices, tf.zeros_like(data.logk.values), data.logk.dense_shape
        )
    else:
        data.logk = tf.zeros_like(data.logk)
    np.testing.assert_array_equal(
        asymmetric_nuisance_mask(data), data.systs.astype(str) == "shape"
    )
    assert not asymmetric_nuisance_mask(data, atol=1).any()
