"""Linear variations of signed generator moments at a zero nominal."""

import h5py
import hist
import numpy as np

from rabbit.tensorwriter import TensorWriter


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
        writer = TensorWriter(systematic_type="normal", allow_empty_bin_migrations=enabled)
        writer.add_channel([axis], "dimuon")
        writer.add_data(np.array([5., 8.]), "dimuon")
        writer.add_process(np.array([0., 8.]), "Y", "dimuon")
        writer.add_process(np.array([5., 0.]), "DY", "dimuon")
        writer.add_systematic([np.array([2., -2.]), np.array([1., -1.])],
                              "scale", "Y", "dimuon", as_difference=True, symmetrize=None)
        name = f"migration_{enabled}.hdf5"
        writer.write(str(tmp_path), name)
        with h5py.File(tmp_path / name) as card:
            proc = list(card["hprocs"].asstr()[:]).index("Y")
            avg, halfdiff = card["hlogk"][:].reshape(2, 2, 2)[:, proc].T
            np.testing.assert_allclose(avg + halfdiff, [2. if enabled else 0., -2.])
            np.testing.assert_allclose(-avg + halfdiff, [1. if enabled else 0., -1.])
