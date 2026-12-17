import functools
import itertools

import numpy as np
import tensorflow as tf
from wums import logging

from rabbit import tfhelpers as tfh

logger = logging.child_logger(__name__)


def compute_batched(model, params, full=False):
    """model.compute_batched(params, full), or compute() vectorized over the
    columns of params [nparams, B] for a model that only defines compute()
    (duck-typed models need not subclass ParamModel)."""
    batched = getattr(model, "compute_batched", None)
    if batched is not None:
        return batched(params, full)
    return tfh.map_batch(lambda param: model.compute(param, full), (params,))


def axes_in_channel_order(names, channel_axes):
    """The channel axes named in `names`, in the channel's storage order.

    A model enumerates its parameter names over these axes and reshapes the
    same parameter slice onto the channel's axes, so both have to use one
    order; the order the axes are listed on the command line is not it.
    """
    wanted = set(names)
    return [a for a in channel_axes if a.name in wanted]


class ParamModel:

    def __init__(self, indata, *args, **kwargs):
        self.indata = indata

        # # a param model must set these attributes
        # self.npoi = # number of true parameters of interest (POIs), reported as POIs in outputs
        # self.npou = # number of model nuisance parameters (parameters of uninterest)
        # self.params = # list of names for all parameters (POIs first, then model nuisances)
        # self.xparamdefault = # default values for all parameters (length nparams)
        # self.is_linear = # define if the model is linear in the parameters
        # self.allowNegativeParam = # define if the POI parameters can be negative or not
        #
        # # optional: Gaussian priors on the model's parameters.
        # # If declared, the Fitter applies them automatically; the model
        # # itself decides whether (and for which parameters) to declare
        # # priors, e.g. via its own --paramModel spec tokens. Priors on
        # # POIs require allowNegativeParam=True (with the squared storage
        # # the penalty would apply to sqrt(poi), so the Fitter raises).
        # self.prior_sigmas = # np.ndarray, shape (nparams,). Entries that are
        #                     # finite and > 0 are Gaussian-constrained at that
        #                     # width; NaN / non-finite / 0 entries leave the
        #                     # corresponding parameter free. Convention is up
        #                     # to the model (e.g. POIs free, POUs constrained).
        # self.prior_means  = # np.ndarray, shape (nparams,). Optional; defaults
        #                     # to self.xparamdefault when not provided.
        #
        # # optional: declare that this model's POIs are NOT results and must
        # # never be blinded -- auxiliary parameters that absorb something
        # # rather than quantities anyone is keeping from the analyst.
        # # (Parameters that are not results are usually better declared as
        # # POUs, which are never blinded, as SaturatedProjectModel does.)
        # #
        # # CompositeParamModel turns the declarations of its submodels into
        # # `blind_exempt_params`, the NAMES of the exempt parameters, because
        # # the Fitter resolves blinding by name and names survive the POI-block
        # # permutation that indices would not.
        # self.blind_exempt = # bool, default False.
        #
        # # optional: the SCALE of the blinding draw, in the POI's own units.
        # # The draw is an absolute shift, so unlike a multiplicative factor it
        # # is NOT scale free: how well it hides depends on the parameter's
        # # units. A POI whose uncertainty is O(1) in its fit units is
        # # offset by well under a sigma and is effectively unblinded.
        # #
        # # The model is the only thing that knows its own units, so it
        # # declares them here: the offset drawn is
        # #     blind_additive_scale * N(0, 5)
        # # and the default of 1.0 reproduces the historical draw exactly.
        # # A POI measured to sigma ~ 1e-3 (alpha_s) is already hidden by
        # # thousands of sigma at the default; a POI in units where sigma is
        # # O(1) or larger should set this to a few times its expected
        # # uncertainty. The Fitter additionally WARNS at startup whenever it
        # # can see a prefit sigma and the drawn offset is small against it.
        # #
        # # A scalar applies to all of the model's POIs. A per-POI array is
        # # also accepted, and is what CompositeParamModel produces: the scale
        # # is in each parameter's OWN units, so submodel declarations compose
        # # as a vector rather than reducing to one value.
        # self.blind_additive_scale = # float or array (npoi,), default 1.0.

    @property
    def nparams(self):
        """Total number of parameters: npoi + npou."""
        return self.npoi + self.npou

    # class function to parse strings as given by the argparse input e.g. --paramModel <Model> <arg[0]> <args[1]> ...
    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        return cls(indata, *args, **kwargs)

    def compute(self, param, full=False):
        """
        Compute an array for the rate per process
        :param param: 1D tensor of explicit parameters in the fit (length nparams)
        :return 2D tensor to be multiplied with [proc,bin] tensor
        """

    def compute_batched(self, params, full=False):
        """
        compute() at the B columns of params [nparams, B]: the rates with the
        batch axis last, [nbins or 1, nproc, B]. For B == 1 this is one call of
        compute(); otherwise compute() is vectorized over the columns. Models
        can override it with a natively batched form.
        """
        return tfh.map_batch(lambda param: self.compute(param, full), (params,))

    def set_param_default(self, expectSignal, allowNegativeParam=False):
        """
        Set default parameter values, used by different param models.
        Only the first npoi entries (true POIs) support the squaring transform;
        model nuisance parameters (npou entries) are always stored directly.
        """
        paramdefault = tf.ones([self.nparams], dtype=self.indata.dtype)
        if expectSignal is not None:
            indices = []
            updates = []
            for signal, value in expectSignal:
                if signal.encode() not in self.params:
                    raise ValueError(
                        f"{signal.encode()} not in list of params: {self.params}"
                    )
                idx = np.where(np.isin(self.params, signal.encode()))[0][0]

                indices.append([idx])
                updates.append(float(value))

            paramdefault = tf.tensor_scatter_nd_update(paramdefault, indices, updates)

        # squaring transform applies only to the npoi true POI entries
        poi_part = paramdefault[: self.npoi]
        nui_part = paramdefault[self.npoi :]

        if allowNegativeParam:
            xpoi_part = poi_part
        else:
            xpoi_part = tf.sqrt(poi_part)

        self.xparamdefault = tf.concat([xpoi_part, nui_part], axis=0)


class CompositeParamModel(ParamModel):
    """
    Multiply different param models together.

    The fitter-facing parameter layout MUST be [all POIs | all POUs] — every
    npoi-sliced consumer assumes it (get_poi squaring & blinding, impacts,
    output reporting). Submodels are therefore concatenated per-block:

        params = [poi(m1), poi(m2), ..., pou(m1), pou(m2), ...]

    and compute() reassembles each submodel's native [poi | pou] vector from
    the two blocks. (A naive per-model concatenation would place an earlier
    model's POUs inside the composite's POI slice whenever a POU-carrying
    model precedes a POI-carrying one — the fitter would then silently
    square and blind those POUs.)

    ``allowNegativeParam`` governs the fitter's single squaring transform of
    the composite POI block, so it is derived from the POI-carrying
    submodels (which must agree); POU-only submodels don't vote. Passing it
    explicitly raises if it conflicts with the submodels.

    Submodel ``prior_sigmas`` / ``prior_means`` declarations and
    ``param_impact_groups`` are propagated through the same permutation.
    """

    def __init__(
        self,
        param_models,
        allowNegativeParam=None,
    ):

        self.param_models = param_models

        self.npoi = sum([m.npoi for m in param_models])
        self.npou = sum([m.npou for m in param_models])

        self.params = np.concatenate(
            [np.asarray(m.params[: m.npoi]) for m in param_models]
            + [np.asarray(m.params[m.npoi :]) for m in param_models]
        )

        self.xparamdefault = tf.concat(
            [m.xparamdefault[: m.npoi] for m in param_models]
            + [m.xparamdefault[m.npoi :] for m in param_models],
            axis=0,
        )

        poi_flags = {bool(m.allowNegativeParam) for m in param_models if m.npoi > 0}
        if len(poi_flags) > 1:
            names = {
                bool(m.allowNegativeParam): type(m).__name__
                for m in param_models
                if m.npoi > 0
            }
            raise ValueError(
                "CompositeParamModel: submodels with POIs disagree on "
                "allowNegativeParam; the fitter applies a single squaring "
                "transform to the composite POI block, so a mix cannot be "
                f"represented (True: {names.get(True)}, False: "
                f"{names.get(False)}). A submodel that needs positivity "
                "inside a permissive composite must declare "
                "allowNegativeParam=True and enforce it in its own compute(), "
                "as AxisNormModel does, or declare its parameters as POUs, "
                "as SaturatedProjectModel does."
            )
        derived = next(iter(poi_flags)) if poi_flags else None
        if allowNegativeParam is None:
            self.allowNegativeParam = derived if derived is not None else False
        else:
            if derived is not None and bool(allowNegativeParam) != derived:
                raise ValueError(
                    f"CompositeParamModel: explicit allowNegativeParam="
                    f"{allowNegativeParam} conflicts with the POI-carrying "
                    f"submodels (allowNegativeParam={derived})."
                )
            self.allowNegativeParam = bool(allowNegativeParam)

        # The product of >1 parameter-dependent factors is nonlinear, and the
        # squaring transform (allowNegativeParam=False) makes even a single
        # linear factor quadratic in the stored parameters.
        n_active = sum(1 for m in param_models if m.nparams > 0)
        self.is_linear = self.nparams == 0 or (
            self.allowNegativeParam
            and n_active <= 1
            and all(m.is_linear for m in param_models if m.nparams > 0)
        )

        # Gaussian priors: propagate submodel declarations (NaN = no prior),
        # permuted like params. Means default to each submodel's own
        # xparamdefault, matching the Fitter's fallback.
        if any(getattr(m, "prior_sigmas", None) is not None for m in param_models):
            sigmas = []
            means = []
            for m in param_models:
                s = getattr(m, "prior_sigmas", None)
                s = (
                    np.asarray(s, dtype=np.float64)
                    if s is not None
                    else np.full(m.nparams, np.nan)
                )
                mu = getattr(m, "prior_means", None)
                mu = (
                    np.asarray(mu, dtype=np.float64)
                    if mu is not None
                    else np.asarray(m.xparamdefault).astype(np.float64)
                )
                sigmas.append(s)
                means.append(mu)
            self.prior_sigmas = np.concatenate(
                [s[: m.npoi] for s, m in zip(sigmas, param_models)]
                + [s[m.npoi :] for s, m in zip(sigmas, param_models)]
            )
            self.prior_means = np.concatenate(
                [v[: m.npoi] for v, m in zip(means, param_models)]
                + [v[m.npoi :] for v, m in zip(means, param_models)]
            )

        # Parameters no submodel wants blinded. Names rather than indices: the
        # Fitter resolves blinding by name, and names survive the POI-block
        # permutation that indices would not.
        exempt = [
            m.params[: m.npoi]
            for m in param_models
            if m.npoi > 0 and getattr(m, "blind_exempt", False)
        ]
        if exempt:
            self.blind_exempt_params = np.concatenate(exempt)

        # The blinding SCALE is in each parameter's own fit units, so it is
        # carried as a per-POI VECTOR rather than reduced to one composite
        # value. Each submodel contributes its own declaration over its own POI
        # slice, which is the same treatment prior_sigmas gets above, and a
        # composite of composites works because the vector is itself a legal
        # declaration.
        #
        # Dropping this is NOT a benign default: the Fitter reads the scale off
        # its effective model, so a submodel declaring scale=7 would blind at
        # scale=1 the moment it is composited -- silently, and in the
        # under-blinding direction. The weak-blinding check would catch it after
        # the fit, since it measures against the postfit sigma, but only after a
        # run has already been spent -- propagating the declaration is what
        # keeps the offset right the first time.
        # Guarded on npoi: with every submodel POI-less the comprehension below
        # is empty and np.concatenate raises. That composition is supported and
        # reached from the CLI -- load_models builds a composite straight from
        # --paramModel, and the whole ABCD family is POI-less -- and it has no
        # POI block to scale in the first place. The Fitter falls back to 1.0
        # through getattr when the attribute is absent.
        if self.npoi:
            self.blind_additive_scale = np.concatenate(
                [
                    np.broadcast_to(
                        np.asarray(
                            getattr(m, "blind_additive_scale", 1.0), dtype=np.float64
                        ),
                        (m.npoi,),
                    )
                    for m in param_models
                    if m.npoi > 0
                ]
            )

        # impact groups are name-based, so a plain merge survives the
        # permutation
        groups = {}
        for m in param_models:
            for k, v in getattr(m, "param_impact_groups", {}).items():
                groups.setdefault(k, []).extend(v)
        if groups:
            self.param_impact_groups = groups

    def compute(self, param, full=False):
        poi_offset = 0
        pou_offset = self.npoi
        results = []
        for m in self.param_models:
            parts = []
            if m.npoi > 0:
                parts.append(param[poi_offset : poi_offset + m.npoi])
            if m.npou > 0:
                parts.append(param[pou_offset : pou_offset + m.npou])
            if len(parts) > 1:
                mparam = tf.concat(parts, axis=0)
            elif parts:
                mparam = parts[0]
            else:
                mparam = param[0:0]
            results.append(m.compute(mparam, full))
            poi_offset += m.npoi
            pou_offset += m.npou

        rnorm = functools.reduce(lambda a, b: a * b, results)
        return rnorm


class Ones(ParamModel):
    """
    multiply all processes with ones
    """

    def __init__(self, indata, **kwargs):
        self.indata = indata
        self.npoi = 0
        self.npou = 0
        self.params = np.array([])
        self.xparamdefault = tf.zeros([0], dtype=self.indata.dtype)

        self.allowNegativeParam = False
        self.is_linear = True

    def compute(self, param, full=False):
        rnorm = tf.ones(self.indata.nproc, dtype=self.indata.dtype)
        rnorm = tf.reshape(rnorm, [1, -1])
        return rnorm


class Mu(ParamModel):
    """
    multiply unconstrained parameter to signal processes, and ones otherwise
    """

    def __init__(self, indata, expectSignal=None, allowNegativeParam=False, **kwargs):
        self.indata = indata

        self.npoi = self.indata.nsignals
        self.npou = 0

        self.params = np.array([s for s in self.indata.signals])

        self.allowNegativeParam = allowNegativeParam

        self.is_linear = self.nparams == 0 or self.allowNegativeParam

        self.set_param_default(expectSignal, allowNegativeParam)

    def compute(self, param, full=False):
        rnorm = tf.concat(
            [
                param,
                tf.ones([self.indata.nproc - param.shape[0]], dtype=self.indata.dtype),
            ],
            axis=0,
        )

        rnorm = tf.reshape(rnorm, [1, -1])
        return rnorm


## CUSTOM FOR MULTIPLE SIGNAL PROCESSES SHARING 1 SIGNAL STRENGTH (ex. VBS WV)
class SharedMu(ParamModel):
    """
    one unconstrained parameter 'r' multiplying ALL signal processes
    (or only the processes given as a comma-separated argument), and ones otherwise

        --paramModel SharedMu                 # every signal process shares r
        --paramModel SharedMu procA,procB     # only these processes
    """

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        if len(args) > 1:
            raise ValueError(
                f"SharedMu takes at most 1 argument (comma-separated processes), got {args}"
            )
        procs = args[0].split(",") if args else None
        return cls(indata, procs, **kwargs)

    def __init__(
        self, indata, procs=None, expectSignal=None, allowNegativeParam=False, **kwargs
    ):
        self.indata = indata

        if procs is None:
            targets = np.asarray(self.indata.signals)
        else:
            targets = np.array(procs).astype("S")
            missing = [p for p in targets if p not in self.indata.procs]
            if missing:
                raise ValueError(
                    f"{missing} not found in processes {self.indata.procs}"
                )
        if len(targets) == 0:
            raise ValueError("SharedMu: no processes to scale")

        # 1 for the tied processes, 0 otherwise -- independent of process ordering
        self.mask = tf.constant(
            np.isin(self.indata.procs, targets).astype(np.float64),
            dtype=self.indata.dtype,
        )

        self.npoi = 1
        self.npou = 0
        self.params = np.array(
            [b"r"]
        )  # bytes: set_param_default compares signal.encode()

        self.allowNegativeParam = allowNegativeParam
        self.is_linear = self.nparams == 0 or self.allowNegativeParam

        self.set_param_default(expectSignal, allowNegativeParam)

    def compute(self, param, full=False):
        # r on the tied processes, 1 everywhere else
        rnorm = 1.0 + (param[0] - 1.0) * self.mask
        return tf.reshape(rnorm, [1, -1])


class Mixture(ParamModel):
    """
    Based on unconstrained parameters x_i
    multiply `primary` process by x_i
    multiply `complementary` process by 1-x_i
    """

    def __init__(
        self,
        indata,
        primary_processes,
        complementary_processes,
        expectSignal=None,
        allowNegativeParam=False,
        **kwargs,
    ):
        self.indata = indata

        if type(primary_processes) == str:
            primary_processes = [primary_processes]

        if type(complementary_processes) == str:
            complementary_processes = [complementary_processes]

        primary_processes = np.array(primary_processes).astype("S")
        complementary_processes = np.array(complementary_processes).astype("S")

        if len(primary_processes) != len(complementary_processes):
            raise ValueError(
                f"Length of pimary and complementary processes has to be the same, but got {len(primary_processes)} and {len(complementary_processes)}"
            )

        if any(n not in self.indata.procs for n in primary_processes):
            not_found = [n for n in primary_processes if n not in self.indata.procs]
            raise ValueError(f"{not_found} not found in processes {self.indata.procs}")

        if any(n not in self.indata.procs for n in complementary_processes):
            not_found = [
                n for n in complementary_processes if n not in self.indata.procs
            ]
            raise ValueError(f"{not_found} not found in processes {self.indata.procs}")

        self.primary_idxs = np.where(np.isin(self.indata.procs, primary_processes))[0]
        self.complementary_idxs = np.where(
            np.isin(self.indata.procs, complementary_processes)
        )[0]
        self.all_idx = np.concatenate([self.primary_idxs, self.complementary_idxs])

        self.npoi = len(primary_processes)
        self.npou = 0
        self.params = np.array(
            [
                f"{p}_{c}_mixing".encode()
                for p, c in zip(
                    primary_processes.astype(str), complementary_processes.astype(str)
                )
            ]
        )

        self.allowNegativeParam = allowNegativeParam
        self.is_linear = False

        self.set_param_default(expectSignal, allowNegativeParam)

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        """
        parsing the input arguments into the constructor, is has to be called as
        --paramModel Mixture <proc_0>,<proc_1>,... <proc_a>,<proc_b>,...
        to introduce a mixing parameter for proc_0 with proc_a, and proc_1 with proc_b, etc.
        """

        if len(args) != 2:
            raise ValueError(
                f"Expected exactly 2 arguments for Mixture model but got {len(args)}"
            )

        primaries = args[0].split(",")
        complementaries = args[1].split(",")

        return cls(indata, primaries, complementaries, **kwargs)

    def compute(self, param, full=False):

        ones = tf.ones(self.nparams, dtype=self.indata.dtype)
        updates = tf.concat([ones * param, ones * (1 - param)], axis=0)

        # Single scatter update
        rnorm = tf.tensor_scatter_nd_update(
            tf.ones(self.indata.nproc, dtype=self.indata.dtype),
            self.all_idx[:, None],
            updates,
        )

        rnorm = tf.reshape(rnorm, [1, -1])
        return rnorm


class SaturatedProjectModel(ParamModel):
    """
    For computing the saturated test statistic of a mapping that is a selection and a
    summation of input bins, e.g. a 'Select' or a 'Project' mapping.
    Add one free parameter for each bin of the mapping output, applied to all bins of the
    input data contributing to it. Bins that do not enter the mapping are left at one.

    The bin scales are auxiliary free parameters, not results, so they are
    declared as POUs (``npoi = 0``). That keeps them out of everything the
    Fitter does to the POI block: they are never blinded, and they never take
    part in its squaring transform, so ``CompositeParamModel`` does not ask
    them to agree with the analysis model on ``allowNegativeParam``.

    The scales multiply YIELDS, so a negative one sends the expected yield
    negative and the Poisson log() to NaN. Positivity is therefore enforced
    here rather than borrowed from the Fitter: the parameters are stored as
    sqrt(scale) and squared in compute().

    Parameters
    ----------
    channel_info : dict
        Channel info of the mapping, used to name the parameters.
    indices : dict
        For each channel of the input data that enters the mapping, the flat index of the
        output bin each of its bins contributes to, and -1 for bins that are not used,
        as returned by 'Mapping.output_indices()'.
    """

    def __init__(
        self,
        indata,
        channel_info,
        indices,
        expectSignal=None,
        **kwargs,
    ):
        self.indata = indata
        self.channel_info_mapping = channel_info

        self.indices = {k: np.asarray(v) for k, v in indices.items()}
        self.nbins_channel = {k: int(v.max()) + 1 for k, v in self.indices.items()}

        for k, v in self.indices.items():
            n_empty = self.nbins_channel[k] - len(np.unique(v[v >= 0]))
            if n_empty:
                logger.warning(
                    f"{n_empty} bins of the mapping output in channel '{k}' have no "
                    "contribution from the input data, their saturated parameters are "
                    "unconstrained and the number of degrees of freedom is overestimated"
                )

        self.npoi = 0
        self.npou = int(sum(self.nbins_channel.values()))

        # bins of the input data that are not used by the mapping point to one extra
        #   parameter that is kept at one
        self.gather_indices = {
            k: tf.constant(np.where(v >= 0, v, self.nbins_channel[k]))
            for k, v in self.indices.items()
        }

        names = []
        for k, nbins in self.nbins_channel.items():
            axes = channel_info[k]["axes"]
            if int(np.prod([a.size for a in axes])) == nbins:
                labels = [
                    "_".join(f"{a.name}{i}" for a, i in zip(axes, idxs))
                    for idxs in itertools.product(*[range(a.size) for a in axes])
                ]
            else:
                # e.g. channels with flow bins, where the axes sizes don't span the output
                labels = [str(i) for i in range(nbins)]
            names.extend([f"saturated_{k}_{label}".encode() for label in labels])

        self.params = np.array(names)

        # no POIs, so there is nothing for the Fitter to transform
        self.allowNegativeParam = True

        # x -> x**2 in compute(), so the model is never linear in its stored
        # parameters
        self.is_linear = self.nparams == 0

        # set_param_default only takes the sqrt of the POI block, so take it
        # here for the POUs: compute() squares them back
        self.set_param_default(expectSignal)
        self.xparamdefault = tf.sqrt(self.xparamdefault)

    def compute(self, param, full=False):
        start = 0
        rnorms = []
        for k, v in self.indata.channel_info.items():
            if v["masked"] and not full:
                continue

            if k in self.indices.keys():
                nbins = self.nbins_channel[k]
                iparam = tf.concat(
                    [
                        tf.square(param[start : start + nbins]),
                        # the trailing entry is the scale of the input bins the
                        # mapping does not use: a physical 1, never squared
                        tf.ones([1], dtype=self.indata.dtype),
                    ],
                    axis=0,
                )
                irnorm = tf.gather(iparam, self.gather_indices[k])
                start += nbins
            else:
                irnorm = tf.ones([v["stop"] - v["start"]], dtype=self.indata.dtype)

            rnorms.append(irnorm)

        rnorm = tf.concat(rnorms, axis=0)
        rnorm = tf.reshape(rnorm, [-1, 1])

        return rnorm


class AxisNormModel(ParamModel):
    """
    One independent normalization parameter per (process, bin-combination) of a
    caller-specified set of axes, within a named channel.  Each process in
    proc_spec gets its own set of per-cell parameters; they are never shared
    across processes.  All other channels and processes are left at scale factor 1.

    Usage::

        --paramModel AxisNormModel <channel> <proc_spec> <axes>

    where proc_spec is ``all`` or a comma-separated list of process names,
    and axes is a comma-separated list of axis names.

    Example (btojpsik: independent per-cell norms for signal and flat bkg)::

        --paramModel AxisNormModel btojpsik_stuff signal,flatBkg bkmm_kaon_pt,bkmm_kaon_eta,bkmm_kaon_charge
    """

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        if len(args) != 3:
            raise ValueError(
                f"AxisNormModel requires exactly 3 positional arguments "
                f"(channel, proc_spec, axes) but got {len(args)}: {args}"
            )
        channel, proc_spec, axes_csv = args
        return cls(indata, channel, proc_spec, axes_csv, **kwargs)

    def __init__(
        self,
        indata,
        channel,
        proc_spec,
        axes_csv,
        expectSignal=None,
        allowNegativeParam=False,
        **kwargs,
    ):
        self.indata = indata

        if channel not in indata.channel_info:
            raise ValueError(
                f"Channel '{channel}' not found in tensor. "
                f"Available: {list(indata.channel_info.keys())}"
            )
        self.channel = channel
        axes = indata.channel_info[channel]["axes"]
        axis_by_name = {a.name: a for a in axes}

        requested_names = [n.strip() for n in axes_csv.split(",")]
        for name in requested_names:
            if name not in axis_by_name:
                raise ValueError(
                    f"Axis '{name}' not found in channel '{channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
        self.requested_axis_names = set(requested_names)
        self.requested_axes = axes_in_channel_order(requested_names, axes)

        if proc_spec == "all":
            target_encoded = list(indata.procs)
        else:
            target_encoded = []
            for name in [p.strip() for p in proc_spec.split(",")]:
                encoded = name.encode() if isinstance(name, str) else name
                if encoded not in indata.procs:
                    raise ValueError(
                        f"Process '{name}' not found in tensor. "
                        f"Available: {[p.decode() if isinstance(p, bytes) else p for p in indata.procs]}"
                    )
                target_encoded.append(encoded)
        self.proc_idxs = [
            int(np.where(indata.procs == p)[0][0]) for p in target_encoded
        ]

        cell_shape = [a.size for a in self.requested_axes]
        self.n_cell = int(np.prod(cell_shape))
        self.npoi = len(self.proc_idxs) * self.n_cell

        names = []
        for proc_encoded in target_encoded:
            proc_name = (
                proc_encoded.decode()
                if isinstance(proc_encoded, bytes)
                else str(proc_encoded)
            )
            for idxs in itertools.product(*[range(s) for s in cell_shape]):
                label = "_".join(
                    f"{a.name}{i}" for a, i in zip(self.requested_axes, idxs)
                )
                names.append(f"norm_{proc_name}_{label}".encode())
        self.params = np.array(names)

        self.npou = 0
        # Enforce non-negativity via x^2 (commented out) or softplus (current) applied inside compute()
        # so this works correctly whether called standalone or inside a composite.
        # allowNegativeParam=True tells the fitter/composite to pass raw x through;
        # the squaring is handled here. Default raw = sqrt(1) = 1 so norm starts at 1 (same true for softplus).
        self.allowNegativeParam = True
        self.is_linear = False
        paramdefault = np.ones(self.npoi, dtype=np.float64)
        if expectSignal is not None:
            for signal, value in expectSignal:
                encoded = signal.encode() if isinstance(signal, str) else signal
                matches = np.where(np.isin(self.params, encoded))[0]
                if len(matches) == 0:
                    raise ValueError(f"{encoded} not in list of params: {self.params}")
                paramdefault[matches[0]] = float(value)
        # x^2
        self.xparamdefault = tf.constant(np.sqrt(paramdefault), dtype=self.indata.dtype)
        # softplus
        _softplus_inv_1 = float(np.log(np.exp(1.0) - 1.0))
        # self.xparamdefault = tf.constant(
        #    _softplus_inv_1 * paramdefault, dtype=self.indata.dtype
        # )

    def compute(self, param, full=False):
        reshape = [
            a.size if a.name in self.requested_axis_names else 1
            for a in self.indata.channel_info[self.channel]["axes"]
        ]
        shape_input = [a.size for a in self.indata.channel_info[self.channel]["axes"]]

        rnorms = []
        for k, v in self.indata.channel_info.items():
            if v["masked"] and not full:
                continue
            nbins_channel = int(np.prod([a.size for a in v["axes"]]))
            irnorm = tf.ones(
                [nbins_channel, self.indata.nproc], dtype=self.indata.dtype
            )
            if k == self.channel:
                for i, proc_idx in enumerate(self.proc_idxs):
                    ipoi = param[i * self.n_cell : (i + 1) * self.n_cell]
                    # x^2
                    scaling = tf.reshape(
                        tf.broadcast_to(
                            tf.reshape(tf.square(ipoi), reshape), shape_input
                        ),
                        [-1, 1],
                    )
                    # softplus
                    # scaling = tf.reshape(
                    #    tf.broadcast_to(tf.reshape(tf.nn.softplus(ipoi), reshape), shape_input), [-1, 1]
                    # )
                    proc_col = tf.one_hot(
                        proc_idx, self.indata.nproc, dtype=self.indata.dtype
                    )
                    irnorm = irnorm + (scaling - 1.0) * tf.reshape(proc_col, [1, -1])
            rnorms.append(irnorm)

        return tf.concat(rnorms, axis=0)


class AxisExpModel(ParamModel):
    """
    Per-(process, cell) exponential background param model.

    For each process in proc_spec and each bin of the cell axes, assigns two
    independent parameters (lnAmpl, slope).  In compute() produces::

        rnorm = exp(lnAmpl_ijk + slope_ijk · x_m)

    where x_m is the normalized center of shape-axis bin m (range [0, 1]).
    Both parameters are unconstrained reals (allowNegativeParam always True):
      lnAmpl controls the per-cell log-amplitude (exp(lnAmpl) is the yield at x=0).
      slope < 0 gives a falling exponential, slope = 0 is flat, slope > 0 is rising.
    The flat-background case (slope = 0) is an interior point, so the Hessian is
    non-degenerate there.  All other channels and processes are left at 1.0.

    Usage::

        --paramModel AxisExpModel <channel> <proc_spec> <shape_axis> <cell_axes>

    Example::

        --paramModel AxisExpModel btojpsik_stuff bkgExp \\
            bkmm_jpsimc_mass \\
            bkmm_kaon_pt,bkmm_kaon_eta,bkmm_kaon_charge
    """

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        if len(args) not in (4, 5):
            raise ValueError(
                f"AxisExpModel requires 4 or 5 positional arguments "
                f"(channel, proc_spec, shape_axis, cell_axes[, slope_axes]) "
                f"but got {len(args)}: {args}"
            )
        channel, proc_spec, shape_axis, cell_axes_csv = args[:4]
        slope_axes_csv = args[4] if len(args) == 5 else None
        return cls(
            indata,
            channel,
            proc_spec,
            shape_axis,
            cell_axes_csv,
            slope_axes_csv=slope_axes_csv,
            **kwargs,
        )

    def __init__(
        self,
        indata,
        channel,
        proc_spec,
        shape_axis,
        cell_axes_csv,
        slope_axes_csv=None,
        expectSignal=None,
        allowNegativeParam=False,
        **kwargs,
    ):
        self.indata = indata

        if channel not in indata.channel_info:
            raise ValueError(
                f"Channel '{channel}' not found in tensor. "
                f"Available: {list(indata.channel_info.keys())}"
            )
        self.channel = channel
        channel_axes = indata.channel_info[channel]["axes"]
        axis_by_name = {a.name: a for a in channel_axes}

        if shape_axis not in axis_by_name:
            raise ValueError(
                f"Shape axis '{shape_axis}' not found in channel '{channel}'. "
                f"Available: {list(axis_by_name.keys())}"
            )

        cell_names = [n.strip() for n in cell_axes_csv.split(",")]
        for name in cell_names:
            if name not in axis_by_name:
                raise ValueError(
                    f"Cell axis '{name}' not found in channel '{channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
            if name == shape_axis:
                raise ValueError(
                    f"Axis '{name}' appears in both shape_axis and cell_axes."
                )
        self.cell_axis_names = set(cell_names)
        self.cell_axes = axes_in_channel_order(cell_names, channel_axes)
        self.shape_axis = shape_axis

        # Slope axes: subset of cell axes; default = all cell axes (per-cell slopes)
        if slope_axes_csv is None:
            slope_names = cell_names
        else:
            slope_names = [n.strip() for n in slope_axes_csv.split(",")]
            bad = [n for n in slope_names if n not in self.cell_axis_names]
            if bad:
                raise ValueError(
                    f"Slope axes {bad} are not in cell_axes '{cell_axes_csv}'. "
                    f"Slope axes must be a subset of cell axes."
                )
        self.slope_axis_names = set(slope_names)
        self.slope_axes = axes_in_channel_order(slope_names, channel_axes)
        slope_shape = [a.size for a in self.slope_axes]
        self.n_slope_groups = int(np.prod(slope_shape))

        if proc_spec == "all":
            target_encoded = list(indata.procs)
        else:
            target_encoded = []
            for name in [p.strip() for p in proc_spec.split(",")]:
                encoded = name.encode() if isinstance(name, str) else name
                if encoded not in indata.procs:
                    raise ValueError(
                        f"Process '{name}' not found in tensor. "
                        f"Available: {[p.decode() if isinstance(p, bytes) else p for p in indata.procs]}"
                    )
                target_encoded.append(encoded)
        self.proc_idxs = [
            int(np.where(indata.procs == p)[0][0]) for p in target_encoded
        ]

        cell_shape = [a.size for a in self.cell_axes]
        self.n_cell = int(np.prod(cell_shape))
        self.npoi = len(self.proc_idxs) * (self.n_cell + self.n_slope_groups)

        names = []
        for proc_encoded in target_encoded:
            proc_name = (
                proc_encoded.decode()
                if isinstance(proc_encoded, bytes)
                else str(proc_encoded)
            )
            for idxs in itertools.product(*[range(s) for s in cell_shape]):
                label = "_".join(f"{a.name}{i}" for a, i in zip(self.cell_axes, idxs))
                names.append(f"lnAmpl_{proc_name}_{label}".encode())
            for idxs in itertools.product(*[range(s) for s in slope_shape]):
                label = "_".join(f"{a.name}{i}" for a, i in zip(self.slope_axes, idxs))
                names.append(f"slope_{proc_name}_{label}".encode())
        self.params = np.array(names)

        # Normalized shape-axis bin centers in [0, 1]
        centers = np.asarray(axis_by_name[shape_axis].centers, dtype=np.float32)
        span = max(float(centers[-1] - centers[0]), 1e-6)
        x_m = (centers - centers[0]) / span
        self.x_m = tf.constant(x_m, dtype=indata.dtype)

        # Reshape helpers built from channel axis ordering
        full_shape = [a.size for a in channel_axes]
        self.full_shape = full_shape
        self.cell_reshape = [
            a.size if a.name in self.cell_axis_names else 1 for a in channel_axes
        ]
        self.slope_cell_reshape = [
            a.size if a.name in self.slope_axis_names else 1 for a in channel_axes
        ]
        self.shape_reshape = [
            a.size if a.name == shape_axis else 1 for a in channel_axes
        ]

        # Always unconstrained: exp(lnAmpl + slope*x) is positive for any real (lnAmpl, slope).
        self.npou = 0
        self.allowNegativeParam = True
        self.is_linear = False
        # Default: lnAmpl=0 → amplitude=1, slope=0 → flat shape.
        self.xparamdefault = tf.zeros([self.npoi], dtype=indata.dtype)

    def compute(self, param, full=False):
        x_reshaped = tf.reshape(self.x_m, self.shape_reshape)

        rnorms = []
        for k, v in self.indata.channel_info.items():
            if v["masked"] and not full:
                continue
            nbins_channel = int(np.prod([a.size for a in v["axes"]]))
            irnorm = tf.ones(
                [nbins_channel, self.indata.nproc], dtype=self.indata.dtype
            )
            if k == self.channel:
                for i, proc_idx in enumerate(self.proc_idxs):
                    stride = self.n_cell + self.n_slope_groups
                    a_poi = param[i * stride : i * stride + self.n_cell]
                    b_poi = param[i * stride + self.n_cell : (i + 1) * stride]
                    a = tf.reshape(a_poi, self.cell_reshape)
                    b = tf.reshape(b_poi, self.slope_cell_reshape)
                    scaling = tf.reshape(
                        tf.broadcast_to(tf.exp(a + b * x_reshaped), self.full_shape),
                        [-1, 1],
                    )
                    proc_col = tf.one_hot(
                        proc_idx, self.indata.nproc, dtype=self.indata.dtype
                    )
                    irnorm = irnorm + (scaling - 1.0) * tf.reshape(proc_col, [1, -1])
            rnorms.append(irnorm)

        return tf.concat(rnorms, axis=0)


def _parse_axis_csv(csv):
    raw = csv.strip()
    if not raw or raw.lower() == "none":
        return []
    return [n.strip() for n in raw.split(",") if n.strip()]


def _parse_group_token(token):
    """Parse a grouping token for AxisExpPolyModel order_axes_csv.

    Supported forms:
      - ``<axis>``: full binning of ``<axis>`` from the reference channel
      - ``<axis>:abs:<e0>:<e1>:...``: group by ``|center|`` into edge intervals
      - ``<axis>:bins:<e0>:<e1>:...``: group by signed ``center`` into edge intervals
    """
    if ":" not in token:
        return token, None, None
    parts = [p.strip() for p in token.split(":")]
    if len(parts) < 4 or parts[1] not in ("abs", "bins"):
        raise ValueError(
            f"Invalid AxisExpPolyModel grouping token '{token}'. Expected "
            "'<axis>', '<axis>:abs:<e0>:<e1>:...', or '<axis>:bins:<e0>:<e1>:...'."
        )
    ax_name, mode = parts[0], parts[1]
    edges = np.array([float(x) for x in parts[2:]], dtype=np.float64)
    if np.any(np.diff(edges) <= 0):
        raise ValueError(
            f"Grouping edges for '{token}' must be strictly increasing, got {edges.tolist()}."
        )
    if mode == "abs" and edges[0] < 0.0:
        raise ValueError(
            f"Absolute grouping edges for '{token}' must be >= 0, got {edges.tolist()}."
        )
    return ax_name, mode, edges


def _map_axis_to_edges(ax_ch, edges, mode, ch_name):
    """Map bin centers (or |centers| when mode=='abs') of `ax_ch` into edge bins."""
    centers_ch = getattr(ax_ch, "centers", None)
    if centers_ch is None:
        raise ValueError(
            f"Axis '{ax_ch.name}' in channel '{ch_name}' has no numeric centers for "
            f"'{mode}' edge grouping."
        )
    vals = np.asarray(centers_ch, dtype=np.float64)
    if mode == "abs":
        vals = np.abs(vals)
    lo, hi = float(edges[0]), float(edges[-1])
    tol = 1e-6 * max(1.0, abs(hi - lo))
    if vals.min() < lo - tol or vals.max() > hi + tol:
        raise ValueError(
            f"Axis '{ax_ch.name}' ({mode}) in channel '{ch_name}' has values "
            f"[{vals.min()}, {vals.max()}] outside grouping edges [{lo}, {hi}]."
        )
    idx = np.searchsorted(edges, vals, side="right") - 1
    idx = np.clip(idx, 0, len(edges) - 2).astype(np.int32)
    return tf.constant(idx, dtype=tf.int32)


def _map_axis_to_ref(ax_ch, ax_ref, ch_name, ref_name):
    """Return int32 gather indices mapping each bin of `ax_ch` to its parent
    bin in `ax_ref`, or `None` if the two axes have identical binning."""
    if ax_ch == ax_ref:
        return None

    edges_ref = getattr(ax_ref, "edges", None)
    edges_ch = getattr(ax_ch, "edges", None)
    centers_ch = getattr(ax_ch, "centers", None)
    if edges_ref is not None and edges_ch is not None and centers_ch is not None:
        edges_ref = np.asarray(edges_ref, dtype=np.float64)
        edges_ch = np.asarray(edges_ch, dtype=np.float64)
        if edges_ch.shape == edges_ref.shape and np.allclose(
            edges_ch, edges_ref, rtol=1e-6, atol=1e-9
        ):
            return None
        centers_ch = np.asarray(centers_ch, dtype=np.float64)
        lo, hi = float(edges_ref[0]), float(edges_ref[-1])
        tol = 1e-6 * max(1.0, abs(hi - lo))
        if centers_ch.min() < lo - tol or centers_ch.max() > hi + tol:
            raise ValueError(
                f"Axis '{ax_ch.name}' in channel '{ch_name}' has bin centers "
                f"[{centers_ch.min()}, {centers_ch.max()}] outside reference "
                f"channel '{ref_name}' range [{lo}, {hi}]."
            )
        idx = np.searchsorted(edges_ref, centers_ch, side="right") - 1
        idx = np.clip(idx, 0, len(edges_ref) - 2).astype(np.int32)
        return tf.constant(idx, dtype=tf.int32)

    ref_vals = list(ax_ref)
    ch_vals = list(ax_ch)
    if ch_vals == ref_vals:
        return None
    try:
        idx = np.array([ref_vals.index(v) for v in ch_vals], dtype=np.int32)
    except ValueError as exc:
        raise ValueError(
            f"Axis '{ax_ch.name}' in channel '{ch_name}' has values {ch_vals} "
            f"not contained in reference channel '{ref_name}' values {ref_vals}."
        ) from exc
    return tf.constant(idx, dtype=tf.int32)


class AxisExpPolyModel(ParamModel):
    """
    Per-(process, cell) exponential-polynomial background param model, general
    order.

        rnorm = exp(lnAmpl_c + sum_{k=1..N} c_k,g_k * P_k(t))

    with t the shape-axis bin centre mapped affinely onto [-1, 1] by the axis
    edges, and P_k a polynomial of degree k orthonormalised on the bin centres
    (modified Gram-Schmidt): zero mean over the bins, orthogonal to the lower
    orders, unit rms.  N = 1 is an exponential slope, N = 2 adds curvature.

    **Orthogonality to the constant.**  lnAmpl is a free constant per cell, so a
    shape term with a nonzero mean over the bins shares a direction with it.  An
    uncentred curvature term (u^2, with u centred on the axis) has 56% of its
    variance along the constant, and made a B+ -> J/psi K+ data fit stall.
    Legendre polynomials on the bin centres already remove nearly all of that
    (<P_2, 1> ~ 1e-2); Gram-Schmidt on the grid removes it exactly, for any
    binning.  It does not decorrelate the fit beyond that: the Poisson Hessian
    weights the bins by the expected yield, so for a steeply falling background
    the orders stay correlated with lnAmpl and with each other.

    **Relation to AxisExpModel.**  For N = 1 the functions are the same but the
    parameters are not.  AxisExpModel uses x = (c - c_first) / (c_last - c_first)
    on the bin centres c; here P_1 = (c - cbar) / s, with cbar and s the mean and
    rms spread of the centres.  AxisExpModel's (lnAmpl, slope) are
    (lnAmpl + c_1 (c_first - cbar) / s, c_1 (c_last - c_first) / s).

    Grouping: lnAmpl over cell_axes, and each polynomial order over its own
    subset of the cell axes (or ``none`` for a single global parameter shared
    across all cells).  Fewer groupings than the order means the remaining
    orders reuse the last one.  A coarser grouping for shape than for amplitude
    is the normal case: every cell needs its own rate, but a shape that is a
    property of the background's kinematics is shared, and sharing it is what
    keeps the parameter count from tracking the cell count.

    Multi-channel sharing: ``channel`` may be a comma-separated list of
    channels (e.g. ``ch_ss,ch_os``).  The first channel is the reference
    channel that defines the cell grid and the orthonormal polynomial basis
    P_k(t).  Every additional channel evaluates the same polynomials P_k(t) at
    its own ``shape_axis`` bin centres (in the reference coordinate t) and maps
    each bin of its cell/order axes to the enclosing bin of the reference
    channel, enabling coarse-to-fine parameter sharing across control and
    signal regions.

    All parameters are model nuisances (POUs), so they are not blinded, and
    unconstrained reals -- exp() of anything real is positive, so there is no
    boundary, no softplus, and no coefficient-positivity degeneracy.  All zeros
    is a flat unit background.  Every order nests the one below it at zero;
    going from order k - 1 to k adds one parameter per process and per group of
    the order-k grouping, so the chi-square difference between adjacent orders
    has that many degrees of freedom (one only for a single process and an
    order-k coefficient shared by all cells).

    Multi-dimensional shape axes: ``shape_axis`` may be a comma-separated list
    of axes (e.g. ``pt,recoUT_quantile``) with matching comma-separated orders
    (e.g. ``3,3`` or ``3,4:5`` where optional ``:M`` caps the total polynomial
    degree ``sum(k_d) <= M``).  The basis is the tensor product of per-axis
    orthonormal Gram-Schmidt bases P_k(t_d) (with P_0 = 1), excluding the
    constant term ``(0, ..., 0)`` carried by ``lnAmpl``.  Terms are ordered by
    ``(sum(k_d), k_0, k_1, ...)`` so lower total degrees nest cleanly inside
    higher ones.

    Usage::

        --paramModel AxisExpPolyModel <channel[,ch2,...]> <proc_spec> \\
            <shape_axis[,shape2,...]> <cell_axes> <order[,o2,...][:max_tot]> \\
            [<axes_for_term_1>[ <axes_for_term_2> ...]]
    """

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        if len(args) < 5:
            raise ValueError(
                f"AxisExpPolyModel requires at least 5 positional arguments "
                f"(channel, proc_spec, shape_axis, cell_axes, order) but got "
                f"{len(args)}: {args}"
            )
        channel, proc_spec, shape_axis, cell_axes_csv, order = args[:5]
        return cls(
            indata,
            channel,
            proc_spec,
            shape_axis,
            cell_axes_csv,
            order,
            order_axes_csv=list(args[5:]) or None,
            **kwargs,
        )

    @staticmethod
    def _build_1d_basis(axis_obj, max_order, axis_name):
        centers = np.asarray(axis_obj.centers, dtype=np.float64)
        edges = np.asarray(axis_obj.edges, dtype=np.float64)
        lo, hi = float(edges[0]), float(edges[-1])
        if not hi > lo:
            raise ValueError(
                f"Shape axis '{axis_name}' has zero width: edges {lo} to {hi}."
            )
        t = 2.0 * (centers - lo) / (hi - lo) - 1.0
        basis = []
        basis_coeffs = []
        for k in range(1, max_order + 1):
            v = t.astype(np.float64) ** k
            c = np.zeros(max_order + 1, dtype=np.float64)
            c[k] = 1.0
            mean_v = float(v.mean())
            v = v - mean_v
            c[0] -= mean_v
            for u, cu in zip(basis, basis_coeffs):
                proj = float(v @ u) / float(u @ u)
                v = v - proj * u
                c = c - proj * cu
            nrm = float(np.sqrt(np.mean(v * v)))
            if nrm < 1e-12:
                raise ValueError(
                    f"Order {k} is degenerate on shape axis '{axis_name}' "
                    f"({len(centers)} bins): the basis collapsed. Lower the order."
                )
            basis.append(v / nrm)
            basis_coeffs.append(c / nrm)
        return edges, lo, hi, basis, basis_coeffs

    def __init__(
        self,
        indata,
        channel,
        proc_spec,
        shape_axis,
        cell_axes_csv,
        order,
        order_axes_csv=None,
        expectSignal=None,
        allowNegativeParam=False,
        **kwargs,
    ):
        self.indata = indata
        if expectSignal is not None:
            raise ValueError(
                "AxisExpPolyModel does not support expectSignal; its parameters "
                "start at zero, a flat unit background."
            )

        channels = [c.strip() for c in channel.split(",") if c.strip()]
        if not channels:
            raise ValueError("AxisExpPolyModel requires at least one channel.")
        if len(set(channels)) != len(channels):
            raise ValueError(f"Channel listed more than once in '{channel}'.")
        for ch in channels:
            if ch not in indata.channel_info:
                raise ValueError(
                    f"Channel '{ch}' not found in tensor. "
                    f"Available: {list(indata.channel_info.keys())}"
                )
        self.channels = channels
        self.channel = channels[0]

        channel_axes = indata.channel_info[self.channel]["axes"]
        axis_by_name = {a.name: a for a in channel_axes}

        shape_names = [s.strip() for s in shape_axis.split(",") if s.strip()]
        if not shape_names:
            raise ValueError("AxisExpPolyModel requires at least one shape axis.")
        if len(set(shape_names)) != len(shape_names):
            raise ValueError(f"Shape axis listed more than once in '{shape_axis}'.")
        for sname in shape_names:
            if sname not in axis_by_name:
                raise ValueError(
                    f"Shape axis '{sname}' not found in channel '{self.channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
        self.shape_axes = shape_names
        self.shape_axis = shape_names[0] if len(shape_names) == 1 else shape_axis

        # Parse order specification: int, "N", "N1,N2", or "N1,N2:M"
        max_total_order = None
        if isinstance(order, (int, np.integer)):
            orders = [int(order)] * len(shape_names)
        else:
            order_str = str(order).strip()
            if ":" in order_str:
                ord_part, tot_part = order_str.split(":", 1)
                max_total_order = int(tot_part.strip())
                if max_total_order < 1:
                    raise ValueError(
                        f"AxisExpPolyModel max total order must be >= 1, got {max_total_order}"
                    )
            else:
                ord_part = order_str
            orders = [int(x.strip()) for x in ord_part.split(",") if x.strip()]
            if len(orders) == 1 and len(shape_names) > 1:
                orders = orders * len(shape_names)
        if len(orders) != len(shape_names):
            raise ValueError(
                f"AxisExpPolyModel got {len(orders)} orders {orders} for "
                f"{len(shape_names)} shape axes {shape_names}."
            )
        if any(o < 1 for o in orders):
            raise ValueError(
                f"AxisExpPolyModel orders must all be >= 1, got {orders}"
            )
        self.orders = tuple(orders)
        self.max_total_order = max_total_order
        self.order = orders[0] if len(shape_names) == 1 else self.orders

        # Enumerate multi-index terms (k_0, ..., k_{D-1}) != (0, ..., 0),
        # ordered by (total_degree, ks) so lower degrees nest cleanly.
        terms = [
            ks
            for ks in itertools.product(*[range(o + 1) for o in orders])
            if any(k > 0 for k in ks)
            and (max_total_order is None or sum(ks) <= max_total_order)
        ]
        terms.sort(key=lambda ks: (sum(ks), ks))
        self.poly_terms = terms
        self.n_terms = len(terms)

        cell_names = _parse_axis_csv(cell_axes_csv)
        shape_name_set = set(shape_names)
        for name in cell_names:
            if name not in axis_by_name:
                raise ValueError(
                    f"Cell axis '{name}' not found in channel '{self.channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
            if name in shape_name_set:
                raise ValueError(
                    f"Axis '{name}' appears in both shape_axis and cell_axes."
                )
        self.cell_axis_names = set(cell_names)
        self.cell_axes = axes_in_channel_order(cell_names, channel_axes)

        if order_axes_csv is None:
            order_axes_csv = [cell_axes_csv]
        groupings = []
        group_specs = []
        for m in range(self.n_terms):
            csv = order_axes_csv[min(m, len(order_axes_csv) - 1)]
            tokens = _parse_axis_csv(csv)
            parsed = [_parse_group_token(tok) for tok in tokens]
            names = [ax_name for ax_name, _, _ in parsed]
            if len(set(names)) != len(names):
                raise ValueError(
                    f"Term-{m+1} ({terms[m]}) lists an axis more than once in '{csv}'."
                )
            bad = [n for n in names if n not in self.cell_axis_names]
            if bad:
                raise ValueError(
                    f"Term-{m+1} ({terms[m]}) axes {bad} are not in cell_axes "
                    f"'{cell_axes_csv}'. They must be a subset of cell_axes."
                )
            spec_by_name = {ax_name: (mode, edges) for ax_name, mode, edges in parsed}
            ordered_axes = axes_in_channel_order(names, channel_axes)
            term_spec = []
            for a in ordered_axes:
                mode, edges = spec_by_name[a.name]
                if mode is None:
                    term_spec.append((a, None, None, a.name, a.size))
                else:
                    lbl = f"abs{a.name}" if mode == "abs" else f"{a.name}bin"
                    term_spec.append((a, mode, edges, lbl, len(edges) - 1))
            groupings.append(names)
            group_specs.append(term_spec)
        self.order_axis_names = [set(g) for g in groupings]
        self.order_axes = [
            [entry[0] for entry in spec] for spec in group_specs
        ]
        self.order_group_specs = group_specs
        self.n_order_groups = [
            int(np.prod([entry[4] for entry in spec])) for spec in group_specs
        ]

        if "@" in proc_spec:
            proc_spec_match, param_tag = proc_spec.split("@", 1)
            param_tag = param_tag.strip()
        else:
            proc_spec_match, param_tag = proc_spec, ""
        if proc_spec_match == "all":
            target_encoded = list(indata.procs)
        else:
            target_encoded = []
            for name in [p.strip() for p in proc_spec_match.split(",")]:
                encoded = name.encode() if isinstance(name, str) else name
                if encoded not in indata.procs:
                    raise ValueError(
                        f"Process '{name}' not found in tensor. "
                        f"Available: {[p.decode() if isinstance(p, bytes) else p for p in indata.procs]}"
                    )
                target_encoded.append(encoded)
        if len(set(target_encoded)) != len(target_encoded):
            raise ValueError(f"Process listed more than once in '{proc_spec}'.")
        self.proc_idxs = [
            int(np.where(indata.procs == p)[0][0]) for p in target_encoded
        ]

        cell_shape = [a.size for a in self.cell_axes]
        self.n_cell = int(np.prod(cell_shape))
        self.stride = self.n_cell + sum(self.n_order_groups)
        self.npou = len(self.proc_idxs) * self.stride

        names = []
        for proc_encoded in target_encoded:
            proc_name = (
                proc_encoded.decode()
                if isinstance(proc_encoded, bytes)
                else str(proc_encoded)
            )
            param_proc = f"{proc_name}_{param_tag}" if param_tag else proc_name
            if self.cell_axes:
                for idxs in itertools.product(*[range(s) for s in cell_shape]):
                    label = "_".join(
                        f"{a.name}{i}" for a, i in zip(self.cell_axes, idxs)
                    )
                    names.append(f"lnAmpl_{param_proc}_{label}".encode())
            else:
                names.append(f"lnAmpl_{param_proc}_global".encode())
            for m, ks in enumerate(self.poly_terms):
                term_tag = (
                    f"poly{ks[0]}"
                    if len(ks) == 1
                    else "poly" + "x".join(str(k) for k in ks)
                )
                spec = self.order_group_specs[m]
                if spec:
                    shp = [entry[4] for entry in spec]
                    for idxs in itertools.product(*[range(s) for s in shp]):
                        label = "_".join(
                            f"{entry[3]}{i}" for entry, i in zip(spec, idxs)
                        )
                        names.append(f"{term_tag}_{param_proc}_{label}".encode())
                else:
                    names.append(f"{term_tag}_{param_proc}_global".encode())
        self.params = np.array(names)

        # Build per-shape-axis 1D orthonormal bases on the reference channel
        ref_bases = {}
        overlaps = [0.0]
        for sname, max_o in zip(shape_names, orders):
            edges, lo, hi, basis, basis_coeffs = self._build_1d_basis(
                axis_by_name[sname], max_o, sname
            )
            ref_bases[sname] = (edges, lo, hi, basis, basis_coeffs)
            overlaps.extend(abs(float(v.mean())) for v in basis)
            n_pts = len(basis[0])
            for i in range(len(basis)):
                for j in range(i + 1, len(basis)):
                    overlaps.append(abs(float(basis[i] @ basis[j]) / n_pts))
        self.basis_max_overlap = max(overlaps)
        if len(shape_names) == 1:
            _, _, _, b0, c0 = ref_bases[shape_names[0]]
            self.basis_coeffs = c0
            self.p_k = [tf.constant(v, dtype=indata.dtype) for v in b0]
        else:
            self.basis_coeffs = {s: ref_bases[s][4] for s in shape_names}

        self.channel_plans = {}
        for ch in self.channels:
            ch_axes = indata.channel_info[ch]["axes"]
            ch_axis_by_name = {a.name: a for a in ch_axes}
            ch_1d = {}
            for sname in shape_names:
                if sname not in ch_axis_by_name:
                    raise ValueError(
                        f"Shape axis '{sname}' not found in channel '{ch}'. "
                        f"Available: {list(ch_axis_by_name.keys())}"
                    )
                ref_edges, lo, hi, ref_basis, ref_coeffs = ref_bases[sname]
                ch_shape_axis = ch_axis_by_name[sname]
                ch_edges = np.asarray(ch_shape_axis.edges, dtype=np.float64)
                n_ch_s = ch_shape_axis.size
                ones = np.ones(n_ch_s, dtype=np.float64)
                if ch == self.channel or (
                    ch_edges.shape == ref_edges.shape
                    and np.allclose(ch_edges, ref_edges, rtol=1e-6, atol=1e-9)
                ):
                    ch_1d[sname] = [ones, *ref_basis]
                else:
                    ch_centers = np.asarray(ch_shape_axis.centers, dtype=np.float64)
                    tol_shape = 1e-6 * max(1.0, abs(hi - lo))
                    if (
                        ch_centers.min() < lo - tol_shape
                        or ch_centers.max() > hi + tol_shape
                    ):
                        raise ValueError(
                            f"Shape axis '{sname}' in channel '{ch}' has bin centers "
                            f"[{ch_centers.min()}, {ch_centers.max()}] outside reference "
                            f"channel '{self.channel}' range [{lo}, {hi}]."
                        )
                    t_ch = 2.0 * (ch_centers - lo) / (hi - lo) - 1.0
                    ch_1d[sname] = [
                        ones,
                        *[np.polyval(c[::-1], t_ch) for c in ref_coeffs],
                    ]

            # Precompute tensor-product basis arrays reshaped onto ch_axes
            shape_reshape = [
                a.size if a.name in shape_name_set else 1 for a in ch_axes
            ]
            p_reshaped = []
            for ks in self.poly_terms:
                # Start with scalar 1.0 in shape_reshape's rank and multiply each active axis
                prod_arr = np.ones(shape_reshape, dtype=np.float64)
                for sname, k_val in zip(shape_names, ks):
                    if k_val == 0:
                        continue
                    vec = ch_1d[sname][k_val]
                    v_shp = [
                        a.size if a.name == sname else 1 for a in ch_axes
                    ]
                    prod_arr = prod_arr * vec.reshape(v_shp)
                p_reshaped.append(tf.constant(prod_arr, dtype=indata.dtype))

            self.channel_plans[ch] = {
                "full_shape": [a.size for a in ch_axes],
                "cell": self._build_group_plan(
                    [(a, None, None, a.name, a.size) for a in self.cell_axes],
                    ch,
                    ch_axes,
                    ch_axis_by_name,
                ),
                "orders": [
                    self._build_group_plan(
                        self.order_group_specs[m], ch, ch_axes, ch_axis_by_name
                    )
                    for m in range(self.n_terms)
                ],
                "p_reshaped": p_reshaped,
                "shape_reshape": shape_reshape,
            }

        ref_plan = self.channel_plans[self.channel]
        self.full_shape = ref_plan["full_shape"]
        self.cell_reshape = ref_plan["cell"]["broadcast_shape"]
        self.order_reshape = [p["broadcast_shape"] for p in ref_plan["orders"]]
        self.shape_reshape = ref_plan["shape_reshape"]
        if len(shape_names) > 1:
            self.p_k = ref_plan["p_reshaped"]

        # Background-shape parameters are not results: declared as model
        # nuisances (POUs) they are never blinded or squared. allowNegativeParam
        # only governs POIs, and a POU-only model does not vote on it in a
        # CompositeParamModel.
        self.npoi = 0
        self.allowNegativeParam = True
        self.is_linear = False
        self.xparamdefault = tf.zeros([self.npou], dtype=indata.dtype)

    def _build_group_plan(self, ref_group_specs, ch_name, ch_axes, ch_axis_by_name):
        if not ref_group_specs:
            return {
                "ref_shape": None,
                "gathers": [],
                "perm": None,
                "broadcast_shape": [1] * len(ch_axes),
            }
        ref_shape = [entry[4] for entry in ref_group_specs]
        gathers = []
        ch_pos = []
        ch_name_to_idx = {a.name: i for i, a in enumerate(ch_axes)}
        for d, (ax_ref, mode, edges, _, _) in enumerate(ref_group_specs):
            if ax_ref.name not in ch_axis_by_name:
                raise ValueError(
                    f"Axis '{ax_ref.name}' from reference channel '{self.channel}' "
                    f"not found in channel '{ch_name}'. "
                    f"Available: {list(ch_axis_by_name.keys())}"
                )
            ax_ch = ch_axis_by_name[ax_ref.name]
            if mode is None:
                gidx = _map_axis_to_ref(ax_ch, ax_ref, ch_name, self.channel)
            else:
                gidx = _map_axis_to_edges(ax_ch, edges, mode, ch_name)
            if gidx is not None:
                gathers.append((d, gidx))
            ch_pos.append(ch_name_to_idx[ax_ref.name])

        perm = list(np.argsort(ch_pos))
        if perm == list(range(len(perm))):
            perm = None

        group_names = {entry[0].name for entry in ref_group_specs}
        broadcast_shape = [a.size if a.name in group_names else 1 for a in ch_axes]
        return {
            "ref_shape": ref_shape,
            "gathers": gathers,
            "perm": perm,
            "broadcast_shape": broadcast_shape,
        }

    @staticmethod
    def _apply_group_plan(param_slice, plan):
        if not plan["gathers"] and plan["perm"] is None:
            return tf.reshape(param_slice, plan["broadcast_shape"])
        t = tf.reshape(param_slice, plan["ref_shape"])
        for axis, gidx in plan["gathers"]:
            t = tf.gather(t, gidx, axis=axis)
        if plan["perm"] is not None:
            t = tf.transpose(t, plan["perm"])
        return tf.reshape(t, plan["broadcast_shape"])

    def compute(self, param, full=False):
        rnorms = []
        for key, v in self.indata.channel_info.items():
            if v["masked"] and not full:
                continue
            nbins_channel = int(np.prod([a.size for a in v["axes"]]))
            irnorm = tf.ones(
                [nbins_channel, self.indata.nproc], dtype=self.indata.dtype
            )
            plan = self.channel_plans.get(key)
            if plan is not None:
                p_reshaped = plan["p_reshaped"]
                for i, proc_idx in enumerate(self.proc_idxs):
                    off = i * self.stride
                    a = self._apply_group_plan(
                        param[off : off + self.n_cell], plan["cell"]
                    )
                    expo = a
                    pos = off + self.n_cell
                    for m in range(self.n_terms):
                        n = self.n_order_groups[m]
                        cm = self._apply_group_plan(
                            param[pos : pos + n], plan["orders"][m]
                        )
                        expo = expo + cm * p_reshaped[m]
                        pos += n
                    scaling = tf.reshape(
                        tf.broadcast_to(tf.exp(expo), plan["full_shape"]), [-1, 1]
                    )
                    # select the column rather than adding (scaling - 1) * one-hot,
                    # which rounds a tiny scaling to 0 and puts inf * 0 = NaN
                    # into the other processes when exp() overflows
                    is_proc = tf.reshape(
                        tf.range(self.indata.nproc) == proc_idx, [1, -1]
                    )
                    irnorm = tf.where(is_proc, scaling, irnorm)
            rnorms.append(irnorm)
        return tf.concat(rnorms, axis=0)


class AxisBernsteinModel(ParamModel):
    """
    Per-(process, cell) first-order Bernstein background param model.

    For each process in proc_spec and each cell, assigns two non-negative
    parameters (c0, c1).  In compute() produces::

        rnorm(x_m) = c0 · (1 − x_m) + c1 · x_m

    where x_m is the normalized center of shape-axis bin m (range [0, 1]).
    c0 is the relative rate at the low edge of the mass window; c1 at the high
    edge.  Non-negativity is enforced via softplus applied inside compute().
    Default c0=c1=1 gives a flat unit background.
    All other channels and processes are left at 1.0.

    Usage::

        --paramModel AxisBernsteinModel <channel> <proc_spec> <shape_axis> <cell_axes>

    Example::

        --paramModel AxisBernsteinModel btojpsik_stuff bkgBernstein \\
            bkmm_jpsimc_mass \\
            bkmm_kaon_pt,bkmm_kaon_eta,bkmm_kaon_charge
    """

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        if len(args) != 4:
            raise ValueError(
                f"AxisBernsteinModel requires exactly 4 positional arguments "
                f"(channel, proc_spec, shape_axis, cell_axes) but got {len(args)}: {args}"
            )
        channel, proc_spec, shape_axis, cell_axes_csv = args
        return cls(indata, channel, proc_spec, shape_axis, cell_axes_csv, **kwargs)

    def __init__(
        self,
        indata,
        channel,
        proc_spec,
        shape_axis,
        cell_axes_csv,
        expectSignal=None,
        allowNegativeParam=False,
        **kwargs,
    ):
        self.indata = indata

        if channel not in indata.channel_info:
            raise ValueError(
                f"Channel '{channel}' not found in tensor. "
                f"Available: {list(indata.channel_info.keys())}"
            )
        self.channel = channel
        channel_axes = indata.channel_info[channel]["axes"]
        axis_by_name = {a.name: a for a in channel_axes}

        if shape_axis not in axis_by_name:
            raise ValueError(
                f"Shape axis '{shape_axis}' not found in channel '{channel}'. "
                f"Available: {list(axis_by_name.keys())}"
            )

        cell_names = [n.strip() for n in cell_axes_csv.split(",")]
        for name in cell_names:
            if name not in axis_by_name:
                raise ValueError(
                    f"Cell axis '{name}' not found in channel '{channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
            if name == shape_axis:
                raise ValueError(
                    f"Axis '{name}' appears in both shape_axis and cell_axes."
                )
        self.cell_axis_names = set(cell_names)
        self.cell_axes = axes_in_channel_order(cell_names, channel_axes)
        self.shape_axis = shape_axis

        if proc_spec == "all":
            target_encoded = list(indata.procs)
        else:
            target_encoded = []
            for name in [p.strip() for p in proc_spec.split(",")]:
                encoded = name.encode() if isinstance(name, str) else name
                if encoded not in indata.procs:
                    raise ValueError(
                        f"Process '{name}' not found in tensor. "
                        f"Available: {[p.decode() if isinstance(p, bytes) else p for p in indata.procs]}"
                    )
                target_encoded.append(encoded)
        self.proc_idxs = [
            int(np.where(indata.procs == p)[0][0]) for p in target_encoded
        ]

        cell_shape = [a.size for a in self.cell_axes]
        self.n_cell = int(np.prod(cell_shape))
        self.npoi = len(self.proc_idxs) * 2 * self.n_cell

        names = []
        for proc_encoded in target_encoded:
            proc_name = (
                proc_encoded.decode()
                if isinstance(proc_encoded, bytes)
                else str(proc_encoded)
            )
            # nominal: independent softplus endpoints
            for prefix in ("c0", "c1"):
                # alternative (lnAmpl+frac): decouples amplitude from shape, avoids 2D null space
                # for prefix in ("lnAmpl", "frac"):
                for idxs in itertools.product(*[range(s) for s in cell_shape]):
                    label = "_".join(
                        f"{a.name}{i}" for a, i in zip(self.cell_axes, idxs)
                    )
                    names.append(f"{prefix}_{proc_name}_{label}".encode())
        self.params = np.array(names)

        # Normalized shape-axis bin centers in [0, 1]
        centers = np.asarray(axis_by_name[shape_axis].centers, dtype=np.float32)
        span = max(float(centers[-1] - centers[0]), 1e-6)
        x_m = (centers - centers[0]) / span
        self.x_m = tf.constant(x_m, dtype=indata.dtype)

        # Reshape helpers built from channel axis ordering
        full_shape = [a.size for a in channel_axes]
        self.full_shape = full_shape
        self.cell_reshape = [
            a.size if a.name in self.cell_axis_names else 1 for a in channel_axes
        ]
        self.shape_reshape = [
            a.size if a.name == shape_axis else 1 for a in channel_axes
        ]

        # Non-negativity via softplus inside compute(); allowNegativeParam=True
        # so the fitter passes raw params through and squaring is not applied.
        # Default raw = softplus_inv(1) ≈ 0.5413 so c0=c1=1 (flat unit background).
        self.npou = 0
        self.allowNegativeParam = True
        self.is_linear = False
        if expectSignal is not None:
            raise ValueError(
                "AxisBernsteinModel does not support expectSignal; "
                "set initial Bernstein coefficients via --expectSignal on another model."
            )
        # nominal: softplus_inv(1) so c0=c1=1 at init (flat unit background)
        _softplus_inv_1 = float(np.log(np.exp(1.0) - 1.0))  # ≈ 0.5413
        self.xparamdefault = tf.constant(
            _softplus_inv_1 * np.ones(self.npoi), dtype=self.indata.dtype
        )
        # alternative (lnAmpl+frac): lnAmpl=0, frac=0 → flat unit background
        # self.xparamdefault = tf.constant(
        #     np.zeros(self.npoi), dtype=self.indata.dtype
        # )

    def compute(self, param, full=False):
        x_reshaped = tf.reshape(self.x_m, self.shape_reshape)

        rnorms = []
        for k, v in self.indata.channel_info.items():
            if v["masked"] and not full:
                continue
            nbins_channel = int(np.prod([a.size for a in v["axes"]]))
            irnorm = tf.ones(
                [nbins_channel, self.indata.nproc], dtype=self.indata.dtype
            )
            if k == self.channel:
                for i, proc_idx in enumerate(self.proc_idxs):
                    # nominal: independent softplus endpoints
                    c0_poi = param[
                        i * 2 * self.n_cell : i * 2 * self.n_cell + self.n_cell
                    ]
                    c1_poi = param[
                        i * 2 * self.n_cell + self.n_cell : (i + 1) * 2 * self.n_cell
                    ]
                    c0 = tf.reshape(tf.nn.softplus(c0_poi), self.cell_reshape)
                    c1 = tf.reshape(tf.nn.softplus(c1_poi), self.cell_reshape)
                    scaling = tf.reshape(
                        tf.broadcast_to(
                            c0 * (1.0 - x_reshaped) + c1 * x_reshaped,
                            self.full_shape,
                        ),
                        [-1, 1],
                    )
                    # alternative (lnAmpl+frac): amplitude decoupled from shape;
                    # 1D null space per empty cell instead of 2D, better-conditioned Hessian
                    # lnAmpl_poi = param[i * 2 * self.n_cell : i * 2 * self.n_cell + self.n_cell]
                    # frac_poi = param[i * 2 * self.n_cell + self.n_cell : (i + 1) * 2 * self.n_cell]
                    # lnAmpl = tf.reshape(lnAmpl_poi, self.cell_reshape)
                    # frac = tf.reshape(frac_poi, self.cell_reshape)
                    # scaling = tf.reshape(
                    #     tf.broadcast_to(
                    #         2.0 * tf.exp(lnAmpl) * (
                    #             tf.sigmoid(frac) * (1.0 - x_reshaped)
                    #             + tf.sigmoid(-frac) * x_reshaped
                    #         ),
                    #         self.full_shape,
                    #     ),
                    #     [-1, 1],
                    # )
                    proc_col = tf.one_hot(
                        proc_idx, self.indata.nproc, dtype=self.indata.dtype
                    )
                    irnorm = irnorm + (scaling - 1.0) * tf.reshape(proc_col, [1, -1])
            rnorms.append(irnorm)

        return tf.concat(rnorms, axis=0)
