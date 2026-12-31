"""Multiplicative exposure and parameter-dependent response in measured bins.

The optional hmeasured_response card group extends additive histograms. For each
process its matrix multiplies products of a signed linear coordinate and a shape
interpolation coordinate. A common log-normal exposure then scales every process.
Measured bins precede masked bins in a Rabbit card.
"""

import h5py
import numpy as np
import tensorflow as tf


class MeasuredResponse:
    def __init__(self, file_group, indata):
        self.nbins = indata.nbins
        self.nproc = indata.nproc
        self.exposure = None
        self.products = {}
        names = {name: i for i, name in enumerate(indata.systs.astype(str))}
        procs = {name: i for i, name in enumerate(indata.procs.astype(str))}
        if not isinstance(file_group, h5py.Group):
            raise ValueError("hmeasured_response must be an HDF5 group")
        attrs = file_group.attrs
        if ("exposure_parameter" in attrs) != ("exposure_up" in attrs):
            raise ValueError("Specify both exposure_parameter and exposure_up")
        if "exposure_parameter" in attrs:
            name = attrs["exposure_parameter"]
            if isinstance(name, bytes):
                name = name.decode()
            if name not in names:
                raise ValueError(f"Unknown exposure parameter {name!r}")
            factor = float(attrs["exposure_up"])
            if not 1 < factor < float("inf"):
                raise ValueError(
                    "The exposure up factor must be finite and greater than one"
                )
            self.exposure = (
                names[name],
                tf.math.log(tf.constant(factor, indata.dtype)),
            )

        for proc, group in file_group.items():
            if indata.symmetric_tensor or indata.systematic_type != "normal":
                raise ValueError(
                    "Response products require an asymmetric normal systematic tensor"
                )
            if proc not in procs:
                raise ValueError(f"Unknown measured response process {proc!r}")
            if not isinstance(group, h5py.Group):
                raise ValueError(f"Expected a response group for {proc}")
            left = self._indices(group, "linear", names)
            right = self._indices(group, "shape", names)
            # The shape columns are ordered like _mthetaalpha: all linear
            # terms first, then all asymmetric interpolation terms.
            cols = right + [i + indata.nsyst for i in right]
            matrix = group.get("derivatives")
            if not isinstance(matrix, h5py.Dataset) or matrix.shape != (
                self.nbins,
                len(left),
                len(cols),
            ):
                raise ValueError(f"Incompatible response-product dimensions for {proc}")
            if matrix.dtype.kind not in "fiu":
                raise ValueError(f"Non-numeric response derivatives for {proc}")
            values = matrix[...].astype(indata.dtype.as_numpy_dtype, copy=False)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite response derivatives for {proc}")
            self.products[procs[proc]] = (
                left,
                cols,
                tf.convert_to_tensor(values.reshape(self.nbins, -1)),
            )
            del values

    @staticmethod
    def _indices(group, key, names):
        dataset = group.get(key)
        if (
            not isinstance(dataset, h5py.Dataset)
            or dataset.ndim != 1
            or not dataset.size
            or h5py.check_string_dtype(dataset.dtype) is None
        ):
            raise ValueError(f"Expected a nonempty {key} name vector in {group.name}")
        labels = dataset.asstr()[:].tolist()
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate {key} parameters in {group.name}")
        unknown = set(labels).difference(names)
        if unknown:
            raise ValueError(
                f"Unknown {key} parameters in {group.name}: {sorted(unknown)}"
            )
        return [names[n] for n in labels]

    def shard(self, start, stop, device):
        """Transfer only the measured rows assigned to this device."""
        local = object.__new__(type(self))
        local.nbins, local.nproc = stop - start, self.nproc
        local.exposure = None
        if self.exposure is not None:
            idx, log_up = self.exposure
            with tf.device(device):
                local.exposure = (idx, tf.identity(log_up))
        local.products = {}
        for p, (left, right, matrix) in self.products.items():
            with tf.device("/CPU:0"):
                rows = matrix[start:stop]
            with tf.device(device):
                local.products[p] = (left, right, tf.identity(rows))
        return local

    def apply(self, theta, interpolation, total, by_process, scales):
        """Apply absolute yield shifts [bin, batch] to the measured rows.

        For replicas the shared response has a single column, broadcast to
        every replica. Generator rows remain in their original units.
        """
        n = self.nbins
        contributions = {}
        for p, (left, right, matrix) in self.products.items():
            a = tf.gather(theta, left)
            b = tf.gather(interpolation, right)
            # Column ordering is linear coordinate first, shape coordinate second.
            products = tf.reshape(
                a[:, None, :] * b[None, :, :], [-1, tf.shape(theta)[1]]
            )
            shift = tf.matmul(matrix, products)
            contributions[p] = shift * scales[p] if p in scales else shift
        measured = total[:n]
        detail = None if by_process is None else by_process[:n]
        if contributions:
            measured = measured + tf.add_n(list(contributions.values()))
            if detail is not None:
                zero = tf.zeros_like(next(iter(contributions.values())))
                detail = detail + tf.stack(
                    [contributions.get(i, zero) for i in range(self.nproc)], axis=1
                )
        if self.exposure is not None:
            idx, log_up = self.exposure
            scale = tf.exp(log_up * theta[idx])
            measured = measured * scale
            if detail is not None:
                detail = detail * scale
        total = tf.concat([measured, total[n:]], axis=0)
        if detail is not None:
            by_process = tf.concat([detail, by_process[n:]], axis=0)
        return total, by_process
