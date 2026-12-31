"""Linear variations of signed generator moments at a zero nominal."""

import h5py
import hist
import numpy as np
import pytest
import scipy.sparse

from rabbit.tensorwriter import SparseHist, TensorWriter
from tests.mcstat_helpers import _fold_fitter, _fold_hist, _set_param


def test_masked_zero_nominal_additive_derivative(tmp_path):
    axis = hist.axis.Integer(0, 2, name="moment", underflow=False, overflow=False)
    reco, gen = "dimuon", "Y1S_masked"
    writer = TensorWriter(systematic_type="normal", allow_negative_expectation=True)
    writer.add_channel([axis], reco)
    writer.add_channel([axis], gen, masked=True)
    writer.add_data(np.array([3.0, 4.0]), reco)
    writer.add_process(np.array([3.0, 4.0]), "Y1S", reco)
    writer.add_process(np.zeros(2), "Y1S", gen)
    writer.add_systematic(
        np.array([1.0, -1.0]), "spin", "Y1S", reco, as_difference=True
    )
    writer.add_systematic(np.array([-2.0, 0.0]), "spin", "Y1S", gen, as_difference=True)
    writer.write(str(tmp_path), "test.hdf5")
    with h5py.File(tmp_path / "test.hdf5") as card:
        np.testing.assert_equal(card["hdata_obs"][:], [3.0, 4.0])
        np.testing.assert_equal(card["hnorm"][:], [3.0, 4.0, 0.0, 0.0])
        np.testing.assert_equal(card["hlogk"][:], [1.0, -1.0, -2.0, 0.0])


def test_additive_detector_migration_into_empty_process_bin(tmp_path):
    axis = hist.axis.Integer(0, 2, name="mass", underflow=False, overflow=False)
    for enabled in (False, True):
        writer = TensorWriter(
            systematic_type="normal", allow_empty_bin_migrations=enabled
        )
        writer.add_channel([axis], "dimuon")
        writer.add_data(np.array([5.0, 8.0]), "dimuon")
        writer.add_process(np.array([0.0, 8.0]), "Y", "dimuon")
        writer.add_process(np.array([5.0, 0.0]), "DY", "dimuon")
        writer.add_systematic(
            [np.array([2.0, -2.0]), np.array([1.0, -1.0])],
            "scale",
            "Y",
            "dimuon",
            as_difference=True,
            symmetrize=None,
        )
        name = f"migration_{enabled}.hdf5"
        writer.write(str(tmp_path), name)
        with h5py.File(tmp_path / name) as card:
            proc = list(card["hprocs"].asstr()[:]).index("Y")
            avg, halfdiff = card["hlogk"][:].reshape(2, 2, 2)[:, proc].T
            np.testing.assert_allclose(avg + halfdiff, [2.0 if enabled else 0.0, -2.0])
            np.testing.assert_allclose(-avg + halfdiff, [1.0 if enabled else 0.0, -1.0])


@pytest.mark.parametrize("sparse,kind", [(True, "normal"), (False, "log_normal")])
def test_reject_unsupported_migrations(sparse, kind):
    with pytest.raises(ValueError, match="dense normal"):
        TensorWriter(
            systematic_type=kind, sparse=sparse, allow_empty_bin_migrations=True
        )


@pytest.mark.parametrize("enabled", [True, False])
def test_migration_with_split_variations(tmp_path, enabled):
    ax = hist.axis.Integer(0, 2, flow=False, name="mass")
    w = TensorWriter(systematic_type="normal", allow_empty_bin_migrations=enabled)
    w.add_channel([ax], "ch0")
    w.add_data(np.array([20.0, 20.0]), "ch0")
    w.add_process(
        _fold_hist(ax, np.array([[0.0, 10.0], [0.0, 10.0]])), "S", fold_axis="mcfold"
    )
    w.add_process(np.array([20.0, 0.0]), "B")
    w.add_systematic(
        _fold_hist(ax, np.array([[1.0, 9.0], [1.0, 9.0]])),
        "migration",
        "S",
        "ch0",
        fold_axis="mcfold",
    )
    w.write(str(tmp_path), "migration.hdf5")
    f = _fold_fitter(tmp_path / "migration.hdf5", tmp_path)
    _set_param(f, "migration", 1.0)
    expected = [22.0 if enabled else 20.0, 18.0]
    np.testing.assert_allclose(f._compute_yields_noBBB()[0], expected)
    np.testing.assert_allclose(f._compute_replica_yields(), [expected, expected])


@pytest.mark.parametrize(
    "masked, signed, enabled, kept",
    [
        (True, True, False, True),
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, True),
    ],
)
def test_sparse_hist_into_dense_writer(masked, signed, enabled, kept):
    ax = hist.axis.Integer(0, 2, flow=False, name="mass")
    shape = hist.axis.Integer(0, 2, flow=False, name="shape")
    writer = TensorWriter(
        systematic_type="normal",
        allow_negative_expectation=signed,
        allow_empty_bin_migrations=enabled,
    )
    writer.add_channel([ax], "ch0", masked=masked)
    writer.add_process(np.array([0.0, 5.0]), "S")
    variations = SparseHist(scipy.sparse.csr_array([1.0, 2.0, 3.0, 4.0]), [ax, shape])
    writer.add_systematic(variations, "syst", "S", "ch0", as_difference=True)
    np.testing.assert_allclose(
        writer.dict_logkavg["ch0"]["S"]["syst_0"], [1.0 if kept else 0.0, 3.0]
    )
