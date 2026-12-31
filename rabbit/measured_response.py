"""Multiplicative exposure and parameter-dependent response in measured bins.

The optional hmeasured_response card group extends additive histograms. For each
process its matrix multiplies products of a signed linear coordinate and a shape
interpolation coordinate. A common log-normal exposure then scales every process.
Measured bins precede masked bins in a Rabbit card.
"""

import tensorflow as tf


class MeasuredResponse:
    def __init__(self, file_group, indata):
        self.nbins = indata.nbins
        self.nproc = indata.nproc
        self.dtype = indata.dtype
        self.exposure = None
        names = indata.systs.astype(str).tolist()
        procs = indata.procs.astype(str).tolist()
        if "exposure_parameter" in file_group.attrs:
            index = names.index(file_group.attrs["exposure_parameter"])
            factor = float(file_group.attrs["exposure_up"])
            if not 1 < factor < float("inf"):
                raise ValueError("The exposure up factor must be finite and greater than one")
            self.exposure = (index, tf.math.log(tf.constant(factor, self.dtype)))
        self.products = {}
        for proc, group in file_group.items():
            left = [names.index(n) for n in group["linear"].asstr()[:]]
            right = [names.index(n) for n in group["shape"].asstr()[:]]
            if indata.symmetric_tensor or indata.systematic_type != "normal":
                raise ValueError("Response products require an asymmetric normal systematic tensor")
            cols = right + [i + indata.nsyst for i in right]
            matrix = group["derivatives"]
            if matrix.shape != (self.nbins, len(left), len(cols)):
                raise ValueError(f"Incompatible response-product dimensions for {proc}")
            self.products[procs.index(proc)] = (
                left, cols, tf.reshape(tf.convert_to_tensor(matrix[:], dtype=self.dtype), [self.nbins, -1])
            )

    def shard(self, start, stop, device):
        """Transfer only the measured rows assigned to this device."""
        local = object.__new__(type(self))
        local.nbins, local.nproc, local.dtype = stop-start, self.nproc, self.dtype
        local.exposure = self.exposure
        local.products = {}
        for p, (left, right, matrix) in self.products.items():
            with tf.device("/CPU:0"):
                rows = matrix[start:stop]
            with tf.device(device):
                local.products[p] = (left, right, tf.identity(rows))
        return local

    def apply(self, theta, interpolation, total, by_process, add_scale=1.0):
        """Evaluate a batch with shapes [bin,B] and optionally [bin,process,B]."""
        n = self.nbins
        contributions = {}
        for p, (left, right, matrix) in self.products.items():
            a = tf.gather(theta, left)
            b = tf.gather(interpolation, right)
            # Column ordering is linear coordinate first, shape coordinate second.
            products = tf.reshape(a[:, None, :] * b[None, :, :], [-1, tf.shape(theta)[1]])
            contributions[p] = add_scale * tf.matmul(matrix, products)
        measured = total[:n]
        detail = None if by_process is None else by_process[:n]
        if contributions:
            measured = measured + tf.add_n(list(contributions.values()))
            if detail is not None:
                zero = tf.zeros_like(next(iter(contributions.values())))
                detail = detail + tf.stack([contributions.get(i, zero) for i in range(self.nproc)], axis=1)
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
