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
    spectrum is steep or the dispersion curve bends. Phase velocities use it too
    (omega of the pick), with the phase read on the nominal row: on steep branches
    the nominal period gives the wrong omega."""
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
                            c_ref_periods=None, c_ref=None, n_branches: int = 10,
                            continuous: bool = True, c_window=None, max_branches: int = 400):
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

    continuous=False gives the classic view: c_k = omega*dist / (X + 2*pi*k) with the
    phase as measured (wrapped), k = -n/2 .. n/2-1, no unwrapping and no model. Same
    values as the continuous view, only the k labels jump where the phase wraps.

    c_window=(cmin, cmax): instead of n_branches around branch 0, return every branch
    that enters [cmin, cmax] at some period (values outside set to NaN). Needed where
    c/U is large (water layers: c/U ~ 2-3 at 10-15 s), where the true branch can be
    20-40 cycles away from the one with c ~ U.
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

    if not continuous:
        S = X.copy()
    elif c_ref is not None and c_ref_periods is not None:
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
    if continuous and (c_ref is None or c_ref_periods is None):
        S = X.copy()
        S[ok] = np.unwrap(X[ok])
        # put branch 0 on the branch with c/U closest to 1.15 (typical fundamental mode)
        target = om * dist_km / (1.15 * Us)
        S = S + 2.0 * np.pi * np.round(np.nanmedian((target - S)[ok]) / (2.0 * np.pi))

    j_values = np.arange(-(n_branches // 2), n_branches - n_branches // 2)
    if c_window is not None and ok.any():
        cmin, cmax = float(c_window[0]), float(c_window[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            jlo = np.floor(np.nanmin((om * dist_km / cmax - S)[ok]) / (2.0 * np.pi))
            jhi = np.ceil(np.nanmax((om * dist_km / cmin - S)[ok]) / (2.0 * np.pi))
        jlo, jhi = int(jlo), int(jhi)
        if jhi - jlo + 1 > max_branches:            # keep the branches nearest branch 0
            jlo, jhi = max(jlo, -max_branches // 2), min(jhi, max_branches // 2)
        j_values = np.arange(jlo, jhi + 1)
    out_sorted = np.full((len(j_values), len(T)), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, j in enumerate(j_values):
            c = om * dist_km / (S + 2.0 * np.pi * j)
            c[c <= 0] = np.nan
            if c_window is not None:
                c[(c < c_window[0]) | (c > c_window[1])] = np.nan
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


def whiten(data: np.ndarray, fs: float, fmin: float, fmax: float,
           smooth_frac: float = 0.2, edge: float = 1.5, pad: float = 1.6) -> np.ndarray:
    """Zero-phase spectral whitening of a correlation, for display and picking.

    The amplitude spectrum is divided by its running mean (window = smooth_frac*fmin
    Hz), flat over the analysed band [fmin, fmax] widened by `pad` (a taper right at
    the band edge pulls the ridge inward: up to 5 % group error at the longest
    period on synthetics; with pad 1.6 the error is below the unwhitened one), and
    cosine-tapered to zero over a further factor `edge`; nothing is kept outside. The weight is real and positive, so
    the phase is unchanged (zero lag stays put, phase velocities are unaffected);
    only the relative weight of the periods changes, which moves the CWT ridge
    where one period dominates the spectrum.
    """
    fmin, fmax = fmin / pad, fmax * pad
    x = np.asarray(data, dtype=float)
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    X = np.fft.rfft(x - x.mean(), nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    df = f[1] - f[0]
    w = max(3, int(round(smooth_frac * fmin / df)) | 1)
    amp = np.convolve(np.abs(X), np.ones(w) / w, mode="same")
    lo, hi = fmin / edge, min(fmax * edge, f[-1])
    weight = np.zeros_like(f)
    band = (f >= fmin) & (f <= fmax)
    weight[band] = 1.0
    left = (f >= lo) & (f < fmin)
    weight[left] = np.sin(0.5 * np.pi * (f[left] - lo) / (fmin - lo)) ** 2
    right = (f > fmax) & (f <= hi)
    if hi > fmax:
        weight[right] = np.cos(0.5 * np.pi * (f[right] - fmax) / (hi - fmax)) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        Xw = np.where(weight > 0, X * weight / np.maximum(amp, 1e-30 * amp.max()), 0.0)
    return np.fft.irfft(Xw, nfft)[:n]


def track_ridge(tf: np.ndarray, freqs: np.ndarray, t_arr: np.ndarray, row0: int, t0: float,
                f_stop: float, slope: float = 0.0, vel_tol: float = 0.08, min_db: float = -30.0):
    """Follow a CWT ridge row by row from (row0, t0) towards f_stop.

    The arrival on the next row is predicted from the local slope d ln t / d ln f
    (start value `slope`, from the user's picks next to the edge; then updated from the
    last tracked rows, so steep branches, where t changes 10-20 % per row, are followed).
    It is the strongest local maximum of |CWT|^2 in time within +-vel_tol of the
    prediction (sub-sample, parabolic) and no more than -min_db below the strongest
    tracked maximum; tracking stops at the first row without one. freqs ascending.
    Returns [(row, t_peak), ...] without the starting row.
    """
    step = 1 if f_stop > freqs[row0] else -1
    dt = t_arr[1] - t_arr[0]
    out, pmax = [], None
    hist = [(np.log(freqs[row0]), np.log(t0))]
    r = row0 + step
    while 0 <= r < len(freqs) and (freqs[r] <= f_stop if step > 0 else freqs[r] >= f_stop):
        if len(hist) >= 3:                       # local slope from the last tracked rows
            lf, lt = np.array(hist[-4:]).T
            if np.ptp(lf) > 0:
                slope = float(np.polyfit(lf, lt, 1)[0])
        lf0, lt0 = hist[-1]
        t_pred = float(np.exp(lt0 + slope * (np.log(freqs[r]) - lf0)))
        lo = max(1, int(np.floor((t_pred * (1 - vel_tol) - t_arr[0]) / dt)))
        hi = min(len(t_arr) - 2, int(np.ceil((t_pred * (1 + vel_tol) - t_arr[0]) / dt)))
        if hi <= lo:
            break
        p = np.abs(tf[r]) ** 2
        seg = np.arange(lo, hi + 1)
        peaks = seg[(p[seg] > p[seg - 1]) & (p[seg] >= p[seg + 1])]
        if len(peaks) == 0:
            break
        k = int(peaks[np.argmax(p[peaks])])
        pmax = p[k] if pmax is None else max(pmax, p[k])
        if 10 * np.log10(p[k] / pmax) < min_db:
            break
        t_pk = t_arr[0] + parabolic_offset(p, k) * dt
        out.append((r, t_pk))
        hist.append((np.log(freqs[r]), np.log(t_pk)))
        r += step
    return out


def track_ridge_time(tf: np.ndarray, freqs: np.ndarray, t_arr: np.ndarray, k0: int, f0: float,
                     f_stop: float, direction: int, per_tol: float = 0.08, min_db: float = -30.0,
                     row_ref=None):
    """Follow a ridge sample by sample in TIME (for steep branches), from (k0, f0).

    At each next time sample the ridge is the strongest local maximum of |CWT|^2 along
    frequency within +-per_tol of the previous frequency (sub-atom, parabolic in log f);
    stops when the frequency passes f_stop, when there is no maximum, or when it is more
    than -min_db below the strongest tracked one. row_ref: per-row normalisation of the
    displayed map (per-period dB), so the maxima are those the user sees.
    Returns [(f_ridge, t), ...].
    """
    lf = np.log(freqs)
    out, f_prev, pmax = [], float(f0), None
    k = k0 + direction
    while 1 <= k < len(t_arr) - 1:
        col = np.abs(tf[:, k]) ** 2
        if row_ref is not None:
            col = col / np.maximum(row_ref, 1e-30)
        sel = np.where((freqs >= f_prev * (1 - per_tol)) & (freqs <= f_prev * (1 + per_tol)))[0]
        sel = sel[(sel > 0) & (sel < len(freqs) - 1)]
        if len(sel) == 0:
            break
        pk = sel[(col[sel] > col[sel - 1]) & (col[sel] >= col[sel + 1])]
        if len(pk) == 0:
            break
        i = int(pk[np.argmax(col[pk])])
        pmax = col[i] if pmax is None else max(pmax, col[i])
        if 10 * np.log10(col[i] / pmax) < min_db:
            break
        x = parabolic_offset(col, i)
        f_r = float(np.exp(np.interp(x, np.arange(len(freqs)), lf)))
        if (f_stop > f0 and f_r > f_stop) or (f_stop < f0 and f_r < f_stop):
            break
        out.append((f_r, float(t_arr[k])))
        f_prev = f_r
        k += direction
    return out


def phase_match_clean(data: np.ndarray, fs: float, dist_km: float, periods, group_vel,
                      half_width: float | None = None, nbins: int = 40):
    """CPS-style phase-matched filter built from a group-velocity pick.

    1. Group delay t_g(f) = dist/U from the picks (median in log-frequency bins, held
       constant outside the picked band); filter phase Psi(f) = 2*pi*int_0^f t_g df.
    2. Compress: X * exp(i*(Psi - 2*pi*f*t_ref)) moves the fundamental mode into a short
       pulse at t_ref (middle of the picked arrivals).
    3. Keep +-half_width seconds around t_ref (cosine edges, default: the longest picked
       period), which removes overtones, other arrivals and noise.
    4. Undo the compression: the fundamental mode comes back with its own phase, so group
       and phase velocities can be measured again on the cleaned trace.
    Returns (cleaned, compressed, t_ref).
    """
    x = np.asarray(data, dtype=float)
    n = len(x)
    T = np.asarray(periods, dtype=float)
    U = np.asarray(group_vel, dtype=float)
    ok = np.isfinite(T) & np.isfinite(U) & (T > 0) & (U > 0)
    T, U = T[ok], U[ok]
    if len(T) < 3:
        raise ValueError("phase match needs at least 3 group-velocity picks")
    lf = np.log(1.0 / T)
    edges = np.linspace(lf.min(), lf.max() + 1e-9, nbins + 1)
    fb, tb = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lf >= a) & (lf < b)
        if m.any():
            fb.append(np.exp(np.median(lf[m])))
            tb.append(np.median(dist_km / U[m]))
    fb, tb = np.array(fb), np.array(tb)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    tg = np.interp(f, fb, tb)                       # constant beyond the picked band
    psi = 2.0 * np.pi * np.concatenate([[0.0], np.cumsum(0.5 * (tg[1:] + tg[:-1]) * np.diff(f))])
    t_ref = float(np.median(tb))
    rot = np.exp(1j * (psi - 2.0 * np.pi * f * t_ref))
    X = np.fft.rfft(x, nfft)
    comp = np.fft.irfft(X * rot, nfft)
    hw = float(half_width) if half_width else float(T.max())
    t = np.arange(nfft) / fs
    w = np.zeros(nfft)
    edge = 0.5 * hw
    core = np.abs(t - t_ref) <= hw
    w[core] = 1.0
    ramp = (np.abs(t - t_ref) > hw) & (np.abs(t - t_ref) <= hw + edge)
    w[ramp] = 0.5 * (1 + np.cos(np.pi * (np.abs(t[ramp] - t_ref) - hw) / edge))
    Xc = np.fft.rfft(comp * w) * np.conj(rot)
    # Only the picked band is replaced by the cleaned signal; outside it the filter has
    # no information (constant delay) and would force the edge velocity onto the ridge,
    # so the original spectrum is kept there (cosine blend over a factor `blend`).
    blend = 1.15
    f_lo, f_hi = fb.min(), fb.max()
    W = np.zeros_like(f)
    W[(f >= f_lo) & (f <= f_hi)] = 1.0
    lo = (f >= f_lo / blend) & (f < f_lo)
    W[lo] = np.sin(0.5 * np.pi * (f[lo] - f_lo / blend) / (f_lo - f_lo / blend)) ** 2
    hi = (f > f_hi) & (f <= f_hi * blend)
    W[hi] = np.cos(0.5 * np.pi * (f[hi] - f_hi) / (f_hi * blend - f_hi)) ** 2
    clean = np.fft.irfft(W * Xc + (1.0 - W) * X, nfft)[:n]
    return clean, comp[:n], t_ref


def merge_ridge_picks(T, U, kind, bin_dlnT: float, blend=(0.5, 2.0),
                      max_offset: float = 0.04, smooth_bins: float = 1.0, smooth_all: bool = True,
                      **_ignored):
    """Merge a group pick made on both ridge sets ("dots" = maximum along velocity,
    "tri" = maximum along period) into one curve.

    1. Slope weights: triangles weigh 0 -> 1 as |d ln U / d ln T| goes from blend[0] to
       blend[1] (smoothstep in ln|s|), dots the complement (triangles are sharp on steep
       parts, dots on flat parts).
    2. Trend: weighted median of ln U in bins of bin_dlnT in ln T, smoothed (two passes,
       the slope of the first pass sets the weights of the second).
    3. Every point gets its position along the trend curve (arc length in (ln T, ln U))
       and its perpendicular offset from it; points more than max_offset (ln units,
       4 %) away are dropped, so steep and flat parts are judged alike.
    4. Bins of bin_dlnT along the curve: weighted mean offset over the neighbouring bins
       (Gaussian, smooth_bins), so there are no steps from switching between the two
       sets or from interleaved points. With smooth_all=False only where both kinds
       meet; elsewhere the point closest to the bin median, unchanged.
    5. Points where the curve would turn back in period are dropped.
    Returns (T_out, U_out, src, kind_out): src = index of the input point nearest each
    output point (for its nominal period); kind_out "dots", "tri" or "blend".
    """
    T = np.asarray(T, dtype=float)
    U = np.asarray(U, dtype=float)
    kind = np.asarray(kind)
    lT, lU = np.log(T), np.log(U)
    b = np.floor((lT - lT.min()) / bin_dlnT).astype(int)
    ub = np.unique(b)

    def wmedian(x, w):
        o = np.argsort(x); x, w = x[o], w[o]
        c = np.cumsum(w)
        return x[np.searchsorted(c, 0.5 * c[-1])] if c[-1] > 0 else np.median(x)

    def weights(slope):
        ls = np.log(np.maximum(np.abs(slope), 1e-6))
        x = np.clip((ls - np.log(blend[0])) / (np.log(blend[1]) - np.log(blend[0])), 0, 1)
        w_tri = x * x * (3 - 2 * x)
        return np.where(kind == "tri", w_tri, 1.0 - w_tri) + 1e-3

    w = np.ones(len(T))
    for _ in range(2):
        cb = np.array([np.median(lT[b == k]) for k in ub])
        mb = np.array([wmedian(lU[b == k], w[b == k]) for k in ub])
        ms = np.array([np.median(mb[max(0, i - 2):i + 3]) for i in range(len(mb))])
        if len(ub) >= 3:
            sb = np.gradient(ms, cb)
            sb = np.array([np.median(sb[max(0, i - 2):i + 3]) for i in range(len(sb))])
        else:
            sb = np.zeros_like(ms)
        slope = np.interp(lT, cb, sb)
        w = weights(slope)

    if len(cb) < 2:
        i = int(np.argmin(np.abs(lU - np.median(lU))))
        return T[[i]], U[[i]], np.array([i]), [str(kind[i])]

    # trend polyline (densified along its arc) with unit normals
    tt = np.linspace(cb.min(), cb.max(), max(400, 40 * len(cb)))
    uu = np.interp(tt, cb, ms)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(tt), np.diff(uu)))])
    fine = np.linspace(0, arc[-1], max(800, int(arc[-1] / (bin_dlnT / 20)) + 1))
    px, py = np.interp(fine, arc, tt), np.interp(fine, arc, uu)
    tx, ty = np.gradient(px), np.gradient(py)
    nrm = np.hypot(tx, ty) + 1e-30
    nx, ny = -ty / nrm, tx / nrm
    a_pt = np.empty(len(T)); d_pt = np.empty(len(T))
    for i in range(len(T)):
        j = int(np.argmin((px - lT[i]) ** 2 + (py - lU[i]) ** 2))
        a_pt[i] = fine[j]
        d_pt[i] = (lT[i] - px[j]) * nx[j] + (lU[i] - py[j]) * ny[j]
    good = np.abs(d_pt) <= max_offset

    ab = np.floor(a_pt / bin_dlnT).astype(int)
    bins = np.unique(ab[good])
    kinds_in = {k: set(kind[(ab == k) & good]) for k in bins}
    T_out, U_out, src, k_out = [], [], [], []
    for k in bins:
        idx = np.where((ab == k) & good)[0]
        neigh = set().union(*[kinds_in.get(k + d, set()) for d in (-1, 0, 1)])
        if len(neigh) < 2 and not smooth_all:
            med = np.median(d_pt[idx])
            i = int(idx[np.argmin(np.abs(d_pt[idx] - med))])
            T_out.append(T[i]); U_out.append(U[i]); src.append(i); k_out.append(str(kind[i]))
            continue
        nb = np.where(good & (np.abs(ab - k) <= 1))[0]
        ac = (k + 0.5) * bin_dlnT
        g = np.exp(-0.5 * ((a_pt[nb] - ac) / (smooth_bins * bin_dlnT)) ** 2) * w[nb]
        d_mean = float(np.sum(g * d_pt[nb]) / g.sum())
        j = int(np.argmin(np.abs(fine - ac)))
        lt_o, lu_o = px[j] + d_mean * nx[j], py[j] + d_mean * ny[j]
        i = int(idx[np.argmin((lT[idx] - lt_o) ** 2 + (lU[idx] - lu_o) ** 2)])
        T_out.append(float(np.exp(lt_o))); U_out.append(float(np.exp(lu_o)))
        src.append(i); k_out.append("blend")
    # along the curve the period must keep increasing (a branch does not turn back in
    # period); a point that does is a hook off the branch (e.g. spurious maxima at the
    # Airy minimum) and is dropped
    keep, tmax = [], -np.inf
    for i in range(len(T_out)):                # T_out is in arc order (bins increasing)
        if T_out[i] >= tmax * (1 - 0.25 * bin_dlnT):
            keep.append(i)
            tmax = max(tmax, T_out[i])
    T_out = [T_out[i] for i in keep]; U_out = [U_out[i] for i in keep]
    src = [src[i] for i in keep]; k_out = [k_out[i] for i in keep]
    o = np.argsort(T_out, kind="stable")
    return (np.asarray(T_out)[o], np.asarray(U_out)[o], np.asarray(src, dtype=int)[o],
            [k_out[i] for i in o])
