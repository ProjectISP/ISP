"""
dispersion_core.py -- numerical core for group / phase velocity measurement on
ambient-noise cross-correlations (EGFs), used by Gui/Frames/frequencytime.py.

No Qt here: every function works on numpy arrays, so it can be tested alone.

Conventions (checked on synthetic noise cross-correlations of known dispersion,
ring of sources, Hankel Green's functions, ISP crossstack conventions):

* ISP crossstack writes two-sided correlations of odd length n = 2N-1 with the
  zero lag at sample index n//2 + 1 (0-based). SurfQuakeCore stacks (even length)
  have it at n//2. ``zero_lag_index`` returns the right one.
* The CWT is the ISP Morlet (conjugated atom), so a row behaves as
  exp(-i*2*pi*f*t) around an arrival.
* For a correlation as stacked (C = X1 * conj(X2), no time derivative) the phase
  of the folded branch at the group arrival t_g of period T obeys

      omega*delta/c = omega*t_g + phi(t_g) + pi/4 + 2*pi*k        (piover4 = +1)

  The old ISP code used -pi/2 (= -pi/4 + lambda, lambda = -pi/4): 3/8 of a cycle
  off; the old code also scaled the instantaneous frequency by fs*pi/2 and read
  the phase one sample off when the velocity crop was on.
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------
# folding
# ----------------------------------------------------------------------------

def zero_lag_index(n: int) -> int:
    """Zero-lag sample (0-based) of a two-sided correlation of length n:
    n//2 + 1 for odd n (ISP crossstack), n//2 for even n (SurfQuakeCore)."""
    return n // 2 + 1 if n % 2 == 1 else n // 2


def fold(data: np.ndarray, branch: str = "Both", z: int | None = None) -> np.ndarray:
    """One-sided trace with sample 0 at zero lag.

    branch: 'Causal' (negative lags, time-reversed), 'Acausal' (positive lags)
    or 'Both' (their mean). Same assignment of the names as the old ISP code."""
    data = np.asarray(data, dtype=float)
    z = zero_lag_index(len(data)) if z is None else int(z)
    causal = data[:z + 1][::-1]
    acausal = data[z:]
    if branch == "Causal":
        return causal.copy()
    if branch == "Acausal":
        return acausal.copy()
    n = min(len(causal), len(acausal))
    return 0.5 * (causal[:n] + acausal[:n])


def end_taper(data: np.ndarray, fraction: float = 0.05) -> np.ndarray:
    """Cosine taper on the last ``fraction`` of a one-sided trace only (the start is
    the zero lag and must stay untouched)."""
    d = np.asarray(data, dtype=float).copy()
    n = int(round(fraction * len(d)))
    if n > 1:
        d[-n:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(n) / (n - 1)))
    return d


def far_field_period(dist_km: float, periods: np.ndarray, phase_vel: np.ndarray,
                     n_wavelengths: float = 2.0) -> float:
    """Longest period with dist >= n_wavelengths * c(T) * T (reference curve).
    Beyond it the far-field phase (pi/4) and the CWT near zero lag are unreliable.
    NaN if no period qualifies."""
    T = np.asarray(periods, float)
    c = np.asarray(phase_vel, float)
    ok = np.isfinite(T) & np.isfinite(c) & (dist_km >= n_wavelengths * c * T)
    return float(T[ok].max()) if ok.any() else np.nan


# ----------------------------------------------------------------------------
# scalogram normalisation and ridge refinement
# ----------------------------------------------------------------------------

def per_period_db(power: np.ndarray, axis: int = 0, floor: float = 1e-30) -> np.ndarray:
    """dB relative to the maximum of each period (the maximum is taken along
    ``axis``, the velocity axis). Weak periods stay visible and pickable."""
    p = np.asarray(power, dtype=float)
    m = np.max(p, axis=axis, keepdims=True)
    return 10.0 * np.log10(np.maximum(p, floor) / np.maximum(m, floor))


def parabolic_offset(y: np.ndarray, i: int) -> float:
    """Sub-sample position of a peak at integer index i (parabola through
    i-1, i, i+1). Returns the fractional index; i itself at the edges."""
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = y0 - 2.0 * y1 + y2
    if not np.isfinite(den) or den >= 0:
        return float(i)
    d = 0.5 * (y0 - y2) / den
    return float(i) + float(np.clip(d, -0.5, 0.5))


def value_at_fractional_index(axis_values: np.ndarray, x: float) -> float:
    """Linear interpolation of an axis at a fractional index."""
    return float(np.interp(x, np.arange(len(axis_values)), axis_values))


# ----------------------------------------------------------------------------
# phase
# ----------------------------------------------------------------------------

def phase_at_time(tf_row: np.ndarray, freq: float, t_arr: np.ndarray, t0: float) -> float:
    """Phase of one CWT row exactly at time t0.

    The conjugated Morlet output turns as exp(-i*2*pi*f*t), so it is demodulated
    first (slowly varying), interpolated at t0, and the rotation is put back.
    This avoids interpolating a phase that wraps between samples and removes the
    one-sample offset of nearest-sample reading. Returns the wrapped phase [rad]."""
    if not np.isfinite(t0) or t0 < t_arr[0] or t0 > t_arr[-1]:
        return np.nan
    rot = np.exp(1j * 2.0 * np.pi * freq * t_arr)
    g = np.asarray(tf_row, dtype=np.complex128) * rot
    gi = np.interp(t0, t_arr, g.real) + 1j * np.interp(t0, t_arr, g.imag)
    return float(np.angle(gi * np.exp(-1j * 2.0 * np.pi * freq * t0)))


def instantaneous_frequency_at(tf_row: np.ndarray, freq: float, t_arr: np.ndarray, t0: float,
                               half_width: int = 3) -> float:
    """Instantaneous frequency [Hz] of one CWT row at time t0.

    The demodulated row g = tf*exp(i*2*pi*f*t) turns at (f - f_inst), so
    f_inst = f - (dphi_g/dt)/(2*pi), with the slope fitted over +-half_width samples.
    Group velocities are best assigned to 1/f_inst (the classical FTAN correction):
    on synthetic correlations this halves the group-velocity error where the
    spectrum is steep or the dispersion curve bends. Phase velocities are better
    left at the nominal period."""
    if not np.isfinite(t0) or t0 < t_arr[0] or t0 > t_arr[-1]:
        return np.nan
    i = int(np.searchsorted(t_arr, t0))
    lo, hi = max(0, i - half_width), min(len(t_arr), i + half_width + 1)
    if hi - lo < 3:
        return np.nan
    g = np.asarray(tf_row[lo:hi], dtype=np.complex128) * np.exp(1j * 2.0 * np.pi * freq * t_arr[lo:hi])
    slope = np.polyfit(t_arr[lo:hi], np.unwrap(np.angle(g)), 1)[0]
    fi = freq - slope / (2.0 * np.pi)
    return float(fi) if fi > 0 else np.nan


def phase_velocity_branches(periods, group_vel, phi, dist_km, piover4: float = 1.0,
                            c_ref_periods=None, c_ref=None, n_branches: int = 10):
    """Phase-velocity candidates on 2*pi branches that are continuous in period.

    periods, group_vel, phi : picked periods [s], group velocities [km/s] and the
                              ridge phase at t_g = dist/U [rad] (same length)
    c_ref_periods, c_ref    : optional reference phase-velocity curve (a model).
                              It only *labels* the branches (branch 0 is the
                              one nearest the reference over the band); it does
                              not change any value.

    Returns (branches, j_values, order): branches[i, m] is the phase velocity on
    branch j_values[i] at the m-th period of the input order. Branches are built
    from X = omega*t_g + phi + piover4*pi/4, made continuous across period by
    unwrapping the residual to the reference (or X itself), so a branch does not
    jump from one colour to another between neighbouring periods.
    """
    T = np.asarray(periods, dtype=float)
    U = np.asarray(group_vel, dtype=float)
    ph = np.asarray(phi, dtype=float)
    order = np.argsort(T)
    Ts, Us, phs = T[order], U[order], ph[order]
    om = 2.0 * np.pi / Ts
    with np.errstate(invalid="ignore", divide="ignore"):
        X = om * dist_km / Us + phs + piover4 * np.pi / 4.0
    ok = np.isfinite(X)
    S = np.full_like(X, np.nan)
    if ok.sum() == 0:
        j_values = np.arange(-(n_branches // 2), n_branches - n_branches // 2)
        return np.full((n_branches, len(T)), np.nan), j_values, order

    if c_ref is not None and c_ref_periods is not None:
        cr = np.interp(Ts, np.asarray(c_ref_periods, float), np.asarray(c_ref, float),
                       left=np.nan, right=np.nan)
        # extrapolate flat outside the reference band (labelling only)
        good = np.isfinite(cr)
        if good.any():
            cr = np.interp(Ts, Ts[good], cr[good])
            target = om * dist_km / cr                     # reference total phase
            r = (target - X) / (2.0 * np.pi)               # cycles, any integer offset
            r_unw = r.copy()
            r_unw[ok] = np.unwrap(2.0 * np.pi * r[ok]) / (2.0 * np.pi)
            S = target - 2.0 * np.pi * r_unw               # = X + 2*pi*integer(T), continuous
            S = S + 2.0 * np.pi * np.round(np.nanmedian(r_unw[ok]))
        else:
            c_ref = None
    if c_ref is None or c_ref_periods is None:
        S = X.copy()
        S[ok] = np.unwrap(X[ok])
        # put branch 0 on the branch with c/U closest to 1.15 (typical fundamental mode)
        target = om * dist_km / (1.15 * Us)
        S = S + 2.0 * np.pi * np.round(np.nanmedian((target - S)[ok]) / (2.0 * np.pi))

    j_values = np.arange(-(n_branches // 2), n_branches - n_branches // 2)
    out_sorted = np.full((n_branches, len(T)), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, j in enumerate(j_values):
            c = om * dist_km / (S + 2.0 * np.pi * j)
            c[c <= 0] = np.nan
            out_sorted[i] = c
    branches = np.full_like(out_sorted, np.nan)
    branches[:, order] = out_sorted
    return branches, j_values, order


def instantaneous_frequency_hz(tf: np.ndarray, fs: float) -> np.ndarray:
    """Instantaneous frequency [Hz] of each CWT row, from the spectral derivative.
    (The old wavelet.phase() multiplied this by fs*pi/2.)"""
    a, n = tf.shape
    f = np.fft.fftfreq(n, d=1.0 / fs)
    d = np.fft.ifft(2j * np.pi * f[None, :] * np.fft.fft(tf, axis=1), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(d / (2j * np.pi * tf))
