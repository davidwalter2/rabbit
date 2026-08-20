"""Minimizer callback and the bookkeeping around a stalled fit.

The callback is what scipy calls once per accepted iteration. Beyond logging it
does two things the fitter relies on: it keeps the last parameter vector, so a
minimizer that raises can be rolled back to the end of the last good iteration,
and it detects a *stall* -- no reduction in loss over a run of iterations.

A stall is worth singling out because it is usually recoverable. scipy's
trust-region methods shrink the trust radius 4x on every rejected step with no
lower bound and hold it in a local variable, so a run of rejections leaves the
minimizer taking infinitesimal steps far from any minimum, with the loss frozen
while the gradient is still large. A fresh minimize() call resets the radius, so
the fitter restarts rather than giving up; these helpers carry the state across
those restarts so the whole thing still reports as one continuous fit.
"""

import time

import numpy as np
from wums import logging

logger = logging.child_logger(__name__)


class FitterCallback:
    def __init__(
        self,
        xv,
        early_stopping=-1,
        grad_probe=None,
        staleness_threshold=0.0,
        staleness_window=5,
        staleness_grace=10,
    ):
        self.iiter = 0
        self.xval = xv

        # Staleness of the preconditioner, measured on the steps the minimizer
        # actually takes. The transform whitens the Hessian where it was built,
        # so in those coordinates the curvature along any direction should be 1.
        # The secant ratio (dg.ds)/(ds.ds) over consecutive accepted iterates
        # estimates exactly that, using two gradients already computed -- it
        # costs nothing. As the fit moves away the ratio drifts off 1, and the
        # Krylov solver starts paying for a transform that no longer conditions
        # anything: a handful of such iterations dominated the wall clock of a
        # 4000-parameter fit (8% of iterations, 65% of the time).
        #
        # Waiting for a full stall is too late -- that is the trust radius
        # already collapsed. This fires while the fit is still moving.
        self.grad_probe = grad_probe
        self.staleness_threshold = staleness_threshold
        self.staleness_window = staleness_window
        self.staleness_grace = staleness_grace
        self.curvature_ratios = []
        self.needs_rebuild = False
        self._prev = None

        self.loss_history = []
        self.time_history = []

        self.t0 = time.time()

        self.early_stopping = early_stopping
        # set just before raising, so fit() can tell a recoverable stall apart
        # from a genuine error and restart instead of giving up
        self.stopped_early = False

    def __call__(self, intermediate_result):
        loss = intermediate_result.fun

        elapsed = time.time() - self.t0
        prev = self.time_history[-1] if self.time_history else 0.0
        dt = elapsed - prev

        logger.debug(
            f"Iteration {self.iiter}: loss {loss}  "
            f"[dt={dt:.2f}s elapsed={elapsed:.2f}s]"
        )
        if np.isnan(loss):
            raise ValueError(f"Loss value is NaN at iteration {self.iiter}")

        if (
            self.early_stopping > 0
            and len(self.loss_history) > self.early_stopping
            and self.loss_history[-self.early_stopping] <= loss
        ):
            self.stopped_early = True
            raise ValueError(
                f"No reduction in loss after {self.early_stopping} iterations, early stopping."
            )

        self.loss_history.append(loss)
        self.time_history.append(elapsed)

        self.xval = intermediate_result.x
        self.iiter += 1

        self._update_staleness(intermediate_result.x)
        if self.needs_rebuild:
            # StopIteration is the only way to halt from a callback:
            # _call_callback_maybe_halt does `callback(res); return False`, so a
            # truthy return is discarded and the minimizer runs on. scipy
            # catches this one and returns a normal result, so unlike the stall
            # path (which raises ValueError out of minimize) nothing is lost.
            raise StopIteration("preconditioner is stale; rebuilding")

    def _update_staleness(self, x):
        """Track the curvature the minimizer sees along the steps it takes.

        ``grad_probe`` returns the (point, gradient) pair of the most recent
        loss evaluation. It is used only when that point is the iterate scipy
        just accepted: a trust-region loop evaluates trial points too, and a
        rejected one would give a secant pair that does not lie along the path.
        """
        if self.staleness_threshold <= 0 or self.grad_probe is None:
            return
        probe = self.grad_probe()
        if probe is None:
            return
        y, g = probe
        if y is None or g is None or y.shape != np.shape(x):
            return
        if not np.array_equal(y, x):
            return  # last evaluation was a rejected trial point
        if self._prev is not None:
            ds = y - self._prev[0]
            dg = g - self._prev[1]
            denom = float(ds @ ds)
            if denom > 0.0:
                ratio = float(dg @ ds) / denom
                if ratio > 0.0:  # negative curvature says nothing about scale
                    self.curvature_ratios.append(ratio)
        self._prev = (np.array(y, copy=True), np.array(g, copy=True))

        if (
            self.iiter >= self.staleness_grace
            and len(self.curvature_ratios) >= self.staleness_window
        ):
            recent = self.curvature_ratios[-self.staleness_window :]
            drift = float(np.median([abs(np.log(r)) for r in recent]))
            if drift > np.log(self.staleness_threshold):
                logger.info(
                    f"Preconditioner has gone stale at iteration {self.iiter}: "
                    f"median curvature along the last {self.staleness_window} "
                    f"steps is {np.exp(drift):.3g}x off the whitened value of 1; "
                    "rebuilding."
                )
                self.needs_rebuild = True


# Relative loss improvement below which a restart counts as having bought
# nothing. Loss values here are O(1e4), so float64 cancellation puts genuine
# improvements no finer than ~1e-9 relative.
RESTART_MIN_IMPROVEMENT = 1e-9


def merge_callbacks(acc, cb):
    """Fold one restart's callback into the accumulated one.

    Callers read loss_history/time_history/iiter to report on the whole fit, so
    the restarts have to look like a single continuous run. Times are offset by
    the elapsed time already accumulated, since each callback clocks from its
    own construction.
    """
    if acc is None:
        return cb
    offset = acc.time_history[-1] if acc.time_history else 0.0
    acc.loss_history.extend(cb.loss_history)
    acc.time_history.extend(t + offset for t in cb.time_history)
    acc.iiter += cb.iiter
    acc.xval = cb.xval
    acc.stopped_early = cb.stopped_early
    acc.needs_rebuild = cb.needs_rebuild
    acc.curvature_ratios.extend(cb.curvature_ratios)
    return acc
