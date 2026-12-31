import warnings

import h5py
import hist
import numpy as np
import tensorflow as tf

from rabbit.h5pyutils_read import makesparsetensor, maketensor


class FitInputData:
    def __init__(self, filename, pseudodata=None, host_memory=False):
        # In multi-device (sharded) fits the full tensors must not
        # materialize on one GPU -- only per-device slices are copied over
        # later -- so all loading is pinned to host memory.
        if host_memory:
            with tf.device("/CPU:0"):
                self._init_impl(filename, pseudodata)
        else:
            self._init_impl(filename, pseudodata)

    def _init_impl(self, filename, pseudodata=None):
        with h5py.File(filename, mode="r") as f:

            # load text arrays from file
            self.procs = f["hprocs"][...]
            self.signals = f["hsignals"][...]
            self.systs = f["hsysts"][...]
            self.systsnoconstraint = f["hsystsnoconstraint"][...]
            self.systgroups = f["hsystgroups"][...]
            self.systgroupidxs = f["hsystgroupidxs"][...]

            self.noiidxs = (
                f["hnoiidxs"][...]
                if "hnoiidxs" in f.keys()
                else f["hnoigroupidxs"][...]
            )

            if "hpseudodatanames" in f.keys():
                self.pseudodatanames = f["hpseudodatanames"][...].astype(str)
            else:
                self.pseudodatanames = []

            # load arrays from file

            if "hdata_cov_inv" in f.keys():
                hdata_cov_inv = f["hdata_cov_inv"]
                self.data_cov_inv = maketensor(hdata_cov_inv)
            else:
                self.data_cov_inv = None

            # load data/pseudodata
            if pseudodata is not None:
                print("Initialize pseudodata")
                hpseudodata_obs = f["hpseudodata"]

                self.pseudodata_obs = maketensor(hpseudodata_obs)
                if "hpseudodatavar" in f.keys():
                    hpseudodata_var = f["hpseudodatavar"]
                    self.pseudodata_var = maketensor(hpseudodata_var)
                else:
                    self.pseudodata_var = None

                # if explicit pseudodata sets are requested, select them (keep all for empty list)
                if len(pseudodata) > 0:
                    # Check if all pseudodata are in self.pseudodatanames
                    if not np.all(np.isin(pseudodata, self.pseudodatanames)):
                        missing = [
                            pd for pd in pseudodata if pd not in self.pseudodatanames
                        ]
                        raise ValueError(f"Missing pseudodata: {missing}")

                    mask = np.isin(self.pseudodatanames, pseudodata)
                    indices = np.where(mask)[0]
                    if not indices.size:
                        raise ValueError(
                            f"Invalid pseudodata choice {pseudodata}. Valid choices are {self.pseudodatanames}"
                        )

                    self.pseudodata_obs = tf.gather(
                        self.pseudodata_obs, indices, axis=1
                    )
                    self.pseudodatanames = self.pseudodatanames[indices]

            self.data_obs = maketensor(f["hdata_obs"])
            if "hdata_var" in f.keys():
                self.data_var = maketensor(f["hdata_var"])
            else:
                self.data_var = None

            # start by creating tensors which read in the hdf5 arrays (optimized for memory consumption)
            self.constraintweights = maketensor(f["hconstraintweights"])

            self.sparse = not "hnorm" in f

            if self.sparse:
                # The TensorWriter sorts the sparse norm/logk indices into
                # canonical row-major order at write time, so consumers can
                # rely on that without an extra tf.sparse.reorder call.
                self.norm = makesparsetensor(f["hnorm_sparse"])
                self.logk = makesparsetensor(f["hlogk_sparse"])
                # Pre-build a CSRSparseMatrix view of logk for use in the
                # fitter's sparse matvec path via sm.matmul, which dispatches
                # to a multi-threaded CSR kernel and is much faster per call
                # than the equivalent gather + unsorted_segment_sum. NOTE:
                # SparseMatrixMatMul has no XLA kernel, so any tf.function
                # that calls sm.matmul must be built with jit_compile=False.
                from tensorflow.python.ops.linalg.sparse import (
                    sparse_csr_matrix_ops as tf_sparse_csr,
                )

                self.logk_csr = tf_sparse_csr.CSRSparseMatrix(self.logk)
            else:
                self.norm = maketensor(f["hnorm"])
                self.logk = maketensor(f["hlogk"])

            # infer some metadata from loaded information
            self.dtype = self.data_obs.dtype
            self.nbins = self.data_obs.shape[-1]
            self.nbinsfull = self.norm.shape[0]
            self.nbinsmasked = self.nbinsfull - self.nbins
            self.nproc = len(self.procs)
            self.nsyst = len(self.systs)
            self.nsystnoconstraint = len(self.systsnoconstraint)
            self.nsignals = len(self.signals)
            self.nsystgroups = len(self.systgroups)
            self.betavar, self.betavar_procs = self._read_beta_variations(f)

            # reference meta data if available
            self.metadata = {}
            if "meta" in f.keys():
                from wums.ioutils import pickle_load_h5py

                self.metadata = pickle_load_h5py(f["meta"])
                self.channel_info = self.metadata["channel_info"]
            else:
                self.channel_info = {
                    "ch0": {
                        "axes": [
                            hist.axis.Integer(
                                0,
                                self.nbins,
                                underflow=False,
                                overflow=False,
                                name="obs",
                            )
                        ]
                    }
                }
                if self.nbinsmasked:
                    self.channel_info["ch1_masked"] = {
                        "axes": [
                            hist.axis.Integer(
                                0,
                                self.nbinsmasked,
                                underflow=False,
                                overflow=False,
                                name="masked",
                            )
                        ]
                    }

            self.symmetric_tensor = self.metadata.get("symmetric_tensor", False)

            if self.metadata.get("exponential_transform", False):
                raise NotImplementedError(
                    "exponential_transform functionality has been removed.   Please use systematic_type normal instead"
                )

            self.systematic_type = self.metadata.get("systematic_type", "log_normal")
            self.measured_response = None
            if "hmeasured_response" in f:
                from rabbit.measured_response import MeasuredResponse

                response = MeasuredResponse(f["hmeasured_response"], self)
                # Empty optional groups leave the standard fitting paths available.
                if response.exposure is not None or response.products:
                    self.measured_response = response

            if "hsumw2" in f.keys():
                self.sumw = maketensor(f["hsumw"])
                self.sumw2 = maketensor(f["hsumw2"])
            else:
                # fallback for older datacards
                kstat = maketensor(f["hkstat"])

                self.sumw = self.expected_events_nominal()
                self.sumw2 = self.sumw**2 / kstat

                self.sumw2 = tf.where(kstat == 0.0, self.sumw, self.sumw2)

            # MC-stat cross-fit fold templates (optional; present only when a
            # process was written with a fold_axis), used by the k-fold
            # jackknife de-biasing in the fitter: [k, nbinsfull, nproc] dense, or
            # in sparse mode [k, nnz] values on the sparsity pattern of self.norm.
            # hsumw2_folds: the per-fold MC-stat variances, same layout.
            split_logk = "hlogk_folds" in f or "hlogk_folds_delta" in f
            if split_logk and "hnorm_folds" not in f:
                raise RuntimeError("Split MC-stat variations require hnorm_folds.")
            if "hnorm_folds" in f:
                self.norm_folds = maketensor(f["hnorm_folds"])
                k = int(self.norm_folds.shape[0])
                if k < 2 or k != f.attrs.get("mcstat_fold_k", k):
                    raise RuntimeError(
                        f"Invalid mcstat_fold_k: expected at least two folds and "
                        f"agreement with hnorm_folds ({k})."
                    )
                self.mcstat_fold_k = k
                # Reject old files before allocating the much larger split logk.
                if (
                    split_logk
                    and k > 2
                    and f.attrs.get("mcstat_fold_logk")
                    not in ("leave_one_out", b"leave_one_out")
                ):
                    raise RuntimeError(
                        f"The input has {k} MC-stat folds with the systematic "
                        "variations of the single folds; the jackknife needs "
                        "those of the samples without one fold. Rewrite it with "
                        "the current TensorWriter (inputs with 2 folds are the same)."
                    )
                if "hsumw2_folds" not in f.keys():
                    raise RuntimeError(
                        "The input has MC-stat fold templates but no per-fold "
                        "variances (hsumw2_folds); rewrite it with the current "
                        "TensorWriter."
                    )
                self.sumw2_folds = maketensor(f["hsumw2_folds"])
                nominal = self.norm.values if self.sparse else self.norm
                if (
                    self.norm_folds.shape[1:] != nominal.shape
                    or self.sumw2_folds.shape != self.norm_folds.shape
                ):
                    raise RuntimeError(
                        "Inconsistent MC-stat nominal or variance shapes."
                    )
                if split_logk:
                    if f.attrs.get("mcstat_fold_variation_policy") not in (
                        "shared_per_bin",
                        b"shared_per_bin",
                    ):
                        warnings.warn(
                            "Legacy split MC-stat variations may share low-count or "
                            "undefined responses for only some replicas. Regenerate "
                            "the tensor for consistent per-bin sharing.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    key = "hlogk_folds_delta" if self.sparse else "hlogk_folds"
                    if key not in f or (
                        "hlogk_folds" in f and "hlogk_folds_delta" in f
                    ):
                        raise RuntimeError(
                            "Inconsistent dense/sparse split logk layout."
                        )
                    if self.sparse:
                        if self.systematic_type == "normal" and f.attrs.get(
                            "mcstat_fold_additive_delta"
                        ) not in ("full_normalization", b"full_normalization"):
                            raise RuntimeError(
                                "Sparse additive split logk needs full-normalization "
                                "deltas. Rewrite it with the current TensorWriter."
                            )
                        if "hmcstat_folded_syst_idx" not in f:
                            raise RuntimeError("Missing hmcstat_folded_syst_idx.")
                        expected = (
                            k,
                            nominal.shape[0],
                            f["hmcstat_folded_syst_idx"].size,
                        )
                    else:
                        expected = (k, *self.logk.shape)
                    shape = tuple(f[key].attrs.get("original_shape", f[key].shape))
                    if shape != expected:
                        raise RuntimeError(
                            f"Invalid {key} shape {shape}, expected {expected}."
                        )
            else:
                self.norm_folds = None
                self.sumw2_folds = None
                self.mcstat_fold_k = None

            # Split-logk tensor [k, nbinsfull, nproc, nsyst] (optional; present
            # only when a systematic was written with a fold_axis): the logk of
            # the k leave-one-out samples of the jackknife, all the folds but one
            # (common.leave_one_out_weights; for k = 2 the folds themselves). When
            # absent, the de-biasing shares one logk across folds.
            if "hlogk_folds" in f.keys():
                self.logk_folds = maketensor(f["hlogk_folds"])
            else:
                self.logk_folds = None

            # Sparse split-logk: logk delta of the leave-one-out samples for the
            # folded systs, [k, nnz, nfolded] on the sparsity pattern of
            # self.norm, + the folded global syst indices.
            if "hlogk_folds_delta" in f.keys():
                self.logk_folds_delta = maketensor(f["hlogk_folds_delta"])
                self.mcstat_folded_syst_idx = maketensor(f["hmcstat_folded_syst_idx"])
            else:
                self.logk_folds_delta = None
                self.mcstat_folded_syst_idx = None

            # compute indices for channels
            ibin = 0
            for channel, info in self.channel_info.items():
                axes = info["axes"]
                flow = info.get("flow", False)
                shape = tuple([a.extent if flow else a.size for a in axes])
                size = int(np.prod(shape))

                start = ibin
                stop = start + size

                info["start"] = start
                info["stop"] = stop

                ibin = stop

            for channel, info in self.channel_info.items():
                print(channel, info)

            self.axis_procs = hist.axis.StrCategory(self.procs, name="processes")

            # Load external likelihood terms (optional). See
            # rabbit.external_likelihood for the per-entry dict schema.
            from rabbit.external_likelihood import read_external_terms_from_h5

            self.external_terms = read_external_terms_from_h5(f.get("external_terms"))
            # per-bin variance convention of the continuous-M moment terms
            # (TensorWriter.add_mc_stat_moment), checked against the fit's
            # bin-by-bin stat setting in the Fitter
            self.mcstat_moment_variance = {}
            if "external_terms" in f:
                for tname, tg in f["external_terms"].items():
                    if "mcstat_variance" in tg.attrs:
                        v = tg.attrs["mcstat_variance"]
                        self.mcstat_moment_variance[tname] = (
                            v.decode() if isinstance(v, bytes) else str(v)
                        )

            # Load unbinned likelihood terms (optional). Unlike external
            # terms these are constructed here rather than in the Fitter:
            # they own large constant tensors and the Fitter only needs to
            # resolve their parameter names. See rabbit.unbinned.
            from rabbit.unbinned import read_unbinned_terms_from_h5

            self.unbinned_terms = read_unbinned_terms_from_h5(
                f.get("unbinned_terms"), dtype=self.dtype
            )

            # Load generic auxiliary array bundles (optional). See rabbit.auxiliary.
            from rabbit.auxiliary import read_auxiliary_from_h5

            self.auxiliary = read_auxiliary_from_h5(f.get("auxiliary"))

    def _read_beta_variations(self, f):
        """Read compact masked-bin responses or the original full-bin layout."""
        responses = f.get("hbetavariations")
        indices = f.get("hbetavariationsprocs")
        if responses is None:
            if indices is not None:
                raise ValueError("hbetavariationsprocs requires hbetavariations")
            return None, None
        if self.sparse:
            raise NotImplementedError("Sparse inputs do not support beta variations")

        if indices is None:
            # Older files include zero rows for the unmasked bins and a column
            # for every process. Only slice after verifying that full shape.
            procs = np.arange(self.nproc, dtype=np.int64)
            expected = (self.nbinsfull, self.nbins, self.nproc)
        else:
            if (
                indices.ndim != 1
                or not 0 < indices.size <= self.nproc
                or not np.issubdtype(indices.dtype, np.integer)
            ):
                raise ValueError(
                    "hbetavariationsprocs must be a nonempty vector of process indices"
                )
            procs = indices[...]
            if (
                np.any(procs < 0)
                or np.any(procs >= self.nproc)
                or np.unique(procs).size != procs.size
            ):
                raise ValueError(
                    f"hbetavariationsprocs requires unique indices in [0, {self.nproc})"
                )
            procs = procs.astype(np.int64, copy=False)
            expected = (self.nbinsmasked, self.nbins, procs.size)

        # The writer flattens the data for chunked I/O. Validate before
        # materializing a potentially large tensor on the device.
        shape = responses.attrs.get("original_shape", responses.shape)
        if not np.array_equal(shape, expected) or responses.size != np.prod(expected):
            raise ValueError(
                f"hbetavariations has shape {shape} and {responses.size} entries, "
                f"expected shape {expected}"
            )
        beta = maketensor(responses)
        if indices is None:
            beta = beta[self.nbins :]
        return beta, procs

    @tf.function
    def expected_events_nominal(self):
        rnorm = tf.ones(self.nproc, dtype=self.dtype)
        mrnorm = tf.expand_dims(rnorm, -1)

        if self.sparse:
            nexpfullcentral = tf.sparse.sparse_dense_matmul(self.norm, mrnorm)
            nexpfullcentral = tf.squeeze(nexpfullcentral, -1)
        else:
            nexpfullcentral = tf.matmul(self.norm, mrnorm)
            nexpfullcentral = tf.squeeze(nexpfullcentral, -1)

        return nexpfullcentral
