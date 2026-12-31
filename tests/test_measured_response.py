"""A measured luminosity scales both background and fitted signal response."""
import h5py
import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model
from tests.test_sparse_fit import make_options


@pytest.mark.parametrize("sparse", [False, True])
def test_exposure_and_response_product(tmp_path, sparse):
    axis = hist.axis.Integer(0, 1, name="bin", underflow=False, overflow=False)
    w = tensorwriter.TensorWriter(systematic_type="normal", sparse=sparse)
    for channel in ("reco", "gen"):
        w.add_channel([axis], channel, masked=channel == "gen")
        w.add_process(np.array([20.]), "S", channel, variances=np.array([4. if channel=="reco" else 0.]))
        w.add_systematic(np.array([3.]), "H", "S", channel, as_difference=True, constrained=False)
    w.add_data(np.array([26.]), "reco")
    w.add_process(np.array([6.]), "B", "reco", variances=np.array([2.]))
    w.add_systematic([np.array([4.]), np.array([-2.])], "prefire", "S", "reco",
                     as_difference=True, symmetrize=None)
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
    fit = fitter.Fitter(data, load_model("Mu", data), make_options(binByBinStatType="gamma"))
    names = data.systs.astype(str).tolist()
    params = np.zeros((len(names), 2))
    for key, v in {"H": [2, -1], "prefire": [1,-1], "lumi": [-1,1]}.items():
        params[names.index(key)] = v
    with tf.GradientTape() as tape:
        x = tf.constant(params)
        tape.watch(x)
        total, detail = fit._compute_yields_noBBB_batched(x, full=True)
        scalar = total[0,0]
    gradient = tape.gradient(scalar, x).numpy()
    # Reco times the luminosity factor, generator in pb.
    expected_signal = [(20+6+4+2*.8)/1.012, (20-3-2+(-1)*(-.4))*1.012]
    expected_background = np.array([6/1.012, 6*1.012])
    np.testing.assert_allclose(detail[0,data.procs.astype(str).tolist().index("S")], expected_signal)
    np.testing.assert_allclose(total, [expected_signal + expected_background, [26,17]])
    np.testing.assert_allclose(gradient[names.index("H"),0], (3+.8)/1.012)
    np.testing.assert_allclose(gradient[names.index("lumi"),0], np.log(1.012)*total[0,0])
    random = np.random.default_rng(291).uniform(-1.5, 1.5, (len(names), 11))
    hel, pref, lum = (random[names.index(name)] for name in ("H", "prefire", "lumi"))
    t = 2*pref
    smooth = np.clip(t*(t*t*(3*t*t-10)+15)/8, -1, 1)
    signal = 20 + 3*hel + (3+smooth)*pref + hel*(.6+.2*smooth)*pref
    expected = np.array([(signal+6) * 1.012**lum, 20+3*hel])
    total, _ = fit._compute_yields_noBBB_batched(tf.constant(random), full=True)
    np.testing.assert_allclose(total, expected, rtol=1e-13)
    # With the truth shifted by H=2, test the actual profiled BB-lite
    # likelihood curvature on Asimov data and propagate to the masked cross
    # section. Its statistical variance uses the nominal effective MC count.
    at = np.zeros(len(names))
    at[names.index("H")] = 2.
    x = tf.constant(at)
    fit.set_nobs(tf.constant([32.],tf.float64))
    with tf.GradientTape(persistent=True) as outer:
        outer.watch(x)
        with tf.GradientTape() as inner:
            inner.watch(x)
            nll = fit._compute_nll_batched(x[:,None])[0]
        g = inner.gradient(nll,x)
    # TensorFlow's sparse matmul gradient does not support pfor vectorization.
    hessian = outer.jacobian(g, x, experimental_use_pfor=False)
    var_h = np.linalg.inv(hessian.numpy())[names.index("H"),names.index("H")]
    variance_masked = 32 + 32**2 * 6/26**2 + (3+.6*2)**2 + (32*np.log(1.012))**2
    np.testing.assert_allclose(3**2 * var_h, variance_masked, rtol=1e-7)
