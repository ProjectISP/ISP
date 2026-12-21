"""
Drop-in replacement for `from stackmaster.core import stack`, limited to the two
methods used in synch_stack_all.py: "robust" and "linear". Needs numpy only.

Robust stack: Pavlis & Vernon (2010), Computers & Geosciences 36, 1325-1335,
written as in stackmaster / NoisePy so results match theirs:
  start from the median trace; each iteration gives trace i the weight
      w_i = |d_i . s| / (||d_i|| * ||d_i - (d_i . s) s||)
  normalizes the weights to sum 1, and restacks; stops when the relative L1
  change per trace falls below `epsilon` or after `maxstep` iterations.

Usage in synch_stack_all.py: replace
    from stackmaster.core import stack
with
    from robust_stack import stack
"""
import numpy as np


def robust(d, epsilon=1e-5, maxstep=10, win=None, stat=False, ref=None):
    """Robust stack of a 2-D array (traces x samples).

    win  : optional (start, end) sample indices; weights are computed only on
           that window, the stack still covers all samples.
    ref  : optional starting trace (default: median of all traces).
    stat : if True, also return the weights and the number of iterations.
    """
    d = np.asarray(d, dtype=float)
    if d.ndim != 2:
        raise ValueError("d must be 2-D: (number of traces, samples)")
    if d.shape[0] == 1:
        out = d[0].copy()
        return (out, np.ones(1), 0) if stat else out
    sl = slice(None) if win is None else slice(int(win[0]), int(win[1]))
    stack = np.median(d, axis=0) if ref is None else np.asarray(ref, dtype=float).copy()
    w = np.ones(d.shape[0]) / d.shape[0]
    res, nstep = np.inf, 0
    while res > epsilon and nstep < maxstep:
        stack0 = stack
        dw = d[:, sl]
        sw = stack[sl]
        dot = dw @ sw                                         # d_i . s
        di_norm = np.linalg.norm(dw, axis=1)
        ri_norm = np.linalg.norm(dw - dot[:, None] * sw[None, :], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.abs(dot) / di_norm / ri_norm
        w[~np.isfinite(w)] = 0.0                              # empty / degenerate traces
        if w.sum() == 0:
            w[:] = 1.0                                        # fall back to a plain mean
        w = w / w.sum()
        stack = w @ d
        norm = np.linalg.norm(stack)
        res = np.linalg.norm(stack - stack0, ord=1) / norm / d.shape[0] if norm > 0 else 0.0
        nstep += 1
    return (stack, w, nstep) if stat else stack


def linear(d):
    return np.mean(np.asarray(d, dtype=float), axis=0)


def stack(d, method="linear", **kwargs):
    method = method.lower()
    if method == "robust":
        return robust(d, **kwargs)
    if method == "linear":
        return linear(d)
    raise ValueError(f"method '{method}' not available here; only 'robust' and 'linear'")
