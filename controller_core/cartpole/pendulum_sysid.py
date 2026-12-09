"""Offline system identification of the real pendulum from free-swing encoder logs.

numpy/scipy only (no mujoco import). Model fitted by FORWARD INTEGRATION
(not zero-crossing heuristics), in the ENCODER angle frame
``phi_enc = counts * RAD_PER_COUNT``::

    thdd = -w2 * sin(phi - phi0) - bI * thd - muI * tanh(thd / eps)

    w2  = mgr / I   (omega0^2)      bI = b / I      muI = mu / I
    phi0 = hanging equilibrium in encoder angle (shared by all segments)

``I`` and ``mgr`` are NOT separately identifiable from free swing: only the
ratio ``w2`` (and the per-inertia friction ``bI``, ``muI``) is. Absolute
``b`` [N m s/rad] and ``mu`` [N m] need ``I`` from CAD / a scale
(see :func:`absolute_friction`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares

COUNTS_PER_REV = 16384
RAD_PER_COUNT = 2.0 * math.pi / COUNTS_PER_REV

#: tanh smoothing velocity of the Coulomb term [rad/s].
COULOMB_EPS = 0.02


@dataclass
class Segment:
    """One ring-down: ``t`` [s, from segment start], ``phi`` [rad, encoder frame]."""

    t: np.ndarray
    phi: np.ndarray
    t_start_abs: float = 0.0
    source: str = ""

    def amplitude(self, phi0: float) -> float:
        return float(abs(self.phi[0] - phi0))


# --------------------------------------------------------------------------- segmentation
def _peak_indices(dev: np.ndarray) -> np.ndarray:
    """Local maxima of |dev| (a flat top counts once, at its LAST sample)."""
    a = np.abs(dev)
    if len(a) < 3:
        return np.array([], dtype=int)
    ge_left = a[1:-1] >= a[:-2]
    gt_right = a[1:-1] > a[2:]
    return np.nonzero(ge_left & gt_right)[0] + 1


def _turning_points(x: np.ndarray, thr: float = 15.0) -> np.ndarray:
    """Zig-zag extrema of ``x``: a reversal counts only after the signal moves ``thr``
    away from the running extreme (rejects +-1 count quantization chatter). A flat
    top/bottom is reported at its LAST sample. The first/last samples are not returned
    unless they are genuine extrema."""
    out = []
    hi = lo = 0
    direction = 0  # +1 rising (tracking a max), -1 falling
    for i in range(1, len(x)):
        if direction >= 0 and x[i] >= x[hi]:
            hi = i
        if direction <= 0 and x[i] <= x[lo]:
            lo = i
        if direction >= 0 and x[hi] - x[i] >= thr:
            out.append(hi)
            direction = -1
            lo = i
        elif direction <= 0 and x[i] - x[lo] >= thr:
            out.append(lo)
            direction = 1
            hi = i
    return np.array(out, dtype=int)


def _rolling_range(t: np.ndarray, x: np.ndarray, half_window_s: float) -> np.ndarray:
    lo = np.searchsorted(t, t - half_window_s, side="left")
    hi = np.searchsorted(t, t + half_window_s, side="right")
    out = np.empty(len(t))
    # O(n * window); windows are ~500 samples, n ~ 1e5 -> acceptable offline
    for i in range(len(t)):
        w = x[lo[i]:hi[i]]
        out[i] = w.max() - w.min()
    return out


def segment_releases(
    t: np.ndarray,
    counts: np.ndarray,
    *,
    rest_range_counts: float = 8.0,
    rest_window_s: float = 0.5,
    min_amplitude_counts: float = 60.0,
    min_block_s: float = 1.0,
    gap_merge_s: float = 0.3,
    peak_tol_frac: float = 0.03,
    peak_tol_counts: float = 3.0,
    min_peak_counts: float = 15.0,
) -> list[Segment]:
    """Split a log into free ring-down segments.

    Activity blocks are separated by rest (rolling counts range <= ``rest_range_counts``
    over ``rest_window_s``). Inside a block the segment starts at the EARLIEST
    turning point after which all later turning-point amplitudes (about the
    block's rest value) are non-increasing -- i.e. after the last large
    non-free motion (hand placing / pushing the rod) -- and ends at the LAST
    turning point (Coulomb stiction then pins the rod; the model has no stick).
    A hand-held plateau at the release amplitude counts as that turning point.
    """
    t = np.asarray(t, dtype=float)
    c = np.asarray(counts, dtype=float)
    if len(t) != len(c) or len(t) < 10:
        return []
    t = t - t[0]
    rng = _rolling_range(t, c, rest_window_s / 2.0)
    active = rng > rest_range_counts

    # contiguous active runs, merging short gaps
    idx = np.nonzero(active)[0]
    if len(idx) == 0:
        return []
    runs: list[list[int]] = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if t[i] - t[prev] > gap_merge_s:
            runs.append([start, prev])
            start = i
        prev = i
    runs.append([start, prev])

    segs: list[Segment] = []
    for a, b in runs:
        if t[b] - t[a] < min_block_s:
            continue
        # rest value: median over the rest stretch following the block (else the tail)
        after = np.nonzero((t > t[b]) & (t <= t[b] + 1.0))[0]
        rest_idx = after if len(after) >= 20 else np.arange(max(a, b - 300), b + 1)
        rest = float(np.median(c[rest_idx]))
        blk_t, blk_c = t[a:b + 1], c[a:b + 1]
        dev = blk_c - rest
        if np.max(np.abs(dev)) < min_amplitude_counts:
            continue
        # light smoothing against +-1 count quantization chatter
        k = 5
        pad = np.pad(dev, (k // 2, k // 2), mode="edge")
        sm = np.array([np.median(pad[i:i + k]) for i in range(len(dev))])
        ext = _turning_points(sm, min_peak_counts)
        # a hand-held plateau at the block start is the release state (v ~ 0): start
        # at the LAST sample still within 2 counts of the first one
        j = 0
        while j + 1 < len(sm) and abs(sm[j + 1] - sm[0]) <= 2.0:
            j += 1
        if len(ext) and ext[0] <= j:
            ext = np.r_[j, ext[1:]]
        else:
            ext = np.r_[j, ext]
        if len(ext) < 3:
            continue
        rngs = np.abs(np.diff(sm[ext]))  # half-swing ranges, centre-independent
        sel = len(rngs) - 1
        for j in range(len(rngs) - 2, -1, -1):
            if rngs[j + 1] <= rngs[j] * (1 + peak_tol_frac) + peak_tol_counts:
                sel = j
            else:
                break
        # drop trailing half-swings smaller than min_peak_counts (stiction chatter)
        last = len(ext) - 1
        while last > sel + 1 and rngs[last - 1] < min_peak_counts:
            last -= 1
        i0, i1 = int(ext[sel]), int(ext[last])
        if i1 - i0 < 50:
            continue
        tt = blk_t[i0:i1 + 1] - blk_t[i0]
        segs.append(Segment(t=tt, phi=blk_c[i0:i1 + 1] * RAD_PER_COUNT,
                            t_start_abs=float(blk_t[i0])))
    return segs


# --------------------------------------------------------------------------- fitting
#: fixed internal RK4 step [s]; (omega*dt)^4 ~ 1e-8 at 11 rad/s, tanh slope*dt ~ 0.2.
INTEGRATION_DT = 1e-3


def _integrate_batch(P: np.ndarray, nsteps: int, dt: float, eps: float):
    """Vectorised RK4 over a batch of parameter rows ``P[b] = (w2, bI, muI, phi0, phi_init,
    thd_init)``. Returns phi, thd arrays of shape (B, nsteps+1) on the ``dt`` grid."""
    w2, bI, muI, phi0 = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    x = P[:, 4].copy()
    v = P[:, 5].copy()
    X = np.empty((len(P), nsteps + 1))
    V = np.empty_like(X)
    X[:, 0], V[:, 0] = x, v

    def acc(xx, vv):
        return -w2 * np.sin(xx - phi0) - bI * vv - muI * np.tanh(vv / eps)

    h = dt
    for k in range(nsteps):
        k1x, k1v = v, acc(x, v)
        k2x, k2v = v + 0.5 * h * k1v, acc(x + 0.5 * h * k1x, v + 0.5 * h * k1v)
        k3x, k3v = v + 0.5 * h * k2v, acc(x + 0.5 * h * k2x, v + 0.5 * h * k2v)
        k4x, k4v = v + h * k3v, acc(x + h * k3x, v + h * k3v)
        x = x + h / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        X[:, k + 1], V[:, k + 1] = x, v
    return X, V


def _hermite(X: np.ndarray, V: np.ndarray, dt: float, t: np.ndarray) -> np.ndarray:
    """phi at sample times ``t`` (1-D) for every batch row, cubic Hermite on the dt grid."""
    i = np.minimum((t / dt).astype(int), X.shape[1] - 2)
    s = t / dt - i
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    h11 = s ** 3 - s ** 2
    return (h00 * X[:, i] + h10 * dt * V[:, i] + h01 * X[:, i + 1] + h11 * dt * V[:, i + 1])


def _model_phi(segments: Sequence[Segment], P: np.ndarray, seg_of_row: np.ndarray, eps: float,
               dt: float = INTEGRATION_DT) -> list[np.ndarray]:
    """Model phi at each segment's sample times for every row (list indexed by row)."""
    tmax = max(float(s.t[-1]) for s in segments)
    nsteps = int(math.ceil(tmax / dt)) + 1
    X, V = _integrate_batch(P, nsteps, dt, eps)
    out = []
    for r in range(len(P)):
        s = segments[int(seg_of_row[r])]
        out.append(_hermite(X[r:r + 1], V[r:r + 1], dt, s.t)[0])
    return out


def simulate(t: np.ndarray, y0: Sequence[float], w2: float, bI: float, muI: float,
             phi0: float, eps: float = COULOMB_EPS) -> np.ndarray:
    """phi(t) from ``y0=(phi, thd)`` at ``t[0]=0`` (same integrator the fit uses)."""
    seg = Segment(t=np.asarray(t, float), phi=np.zeros(len(t)))
    P = np.array([[w2, bI, muI, phi0, y0[0], y0[1]]], dtype=float)
    return _model_phi([seg], P, np.array([0]), eps)[0]


@dataclass
class FitResult:
    omega0_radps: float
    omega0_sigma: float
    w2: float
    w2_sigma: float
    b_over_I: float
    b_over_I_sigma: float
    mu_over_I: float
    mu_over_I_sigma: float
    phi0_rad: float
    phi0_sigma_rad: float
    residual_rms_rad: float
    n_samples: int
    n_segments: int
    segment_amplitudes_rad: list = field(default_factory=list)
    segment_omega_radps: list = field(default_factory=list)
    amplitude_span: float = 1.0
    b_mu_degenerate: bool = True
    b_mu_correlation: float = float("nan")
    success: bool = True
    note: str = ("I and mgr are NOT separately identifiable from free swing (only omega0^2 = mgr/I "
                 "and the per-inertia friction b/I, mu/I); absolute b, mu need I from CAD or a scale.")

    def to_dict(self) -> dict:
        return {k: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
                for k, v in self.__dict__.items()}


def _initial_guess(seg: Segment) -> tuple[float, float]:
    """(omega estimate from late half-cycles, rest angle) by turning-point spacing."""
    counts = seg.phi / RAD_PER_COUNT
    ext = _turning_points(counts, 15.0)
    if len(ext) >= 3:
        half = np.diff(seg.t[ext])
        w = math.pi / float(np.median(half[-min(4, len(half)):]))
        mid = float(np.mean(seg.phi[ext[-2:]]))
    else:
        w = 10.0
        mid = float(np.mean([seg.phi.max(), seg.phi.min()]))
    return float(np.clip(w, 3.0, 60.0)), mid


def fit_free_swing(segments: Sequence[Segment], *, eps: float = COULOMB_EPS,
                   degenerate_span: float = 3.0) -> FitResult:
    """Joint nonlinear least squares over all segments (shared w2, bI, muI, phi0;
    per-segment initial (phi, thd)). Residuals in radians, sigmas from the
    Jacobian at the optimum scaled by the residual variance."""
    segments = [s for s in segments if len(s.t) > 20]
    if not segments:
        raise ValueError("no usable segments")
    ws, mids = zip(*[_initial_guess(s) for s in segments])
    w_init = float(np.median(ws))
    phi0_init = float(np.median(mids))
    nseg = len(segments)

    def unpack(x):
        return x[0], x[1], x[2], x[3], x[4:].reshape(nseg, 2)

    def rows_for(x, perturb=None):
        """Parameter rows for the residual (base only) or the Jacobian (base + one
        forward-difference column per parameter that influences each segment)."""
        w2, bI, muI, phi0, y0 = unpack(x)
        rows, owner, col = [], [], []
        for k in range(nseg):
            base = np.array([w2, bI, muI, phi0, y0[k, 0], y0[k, 1]])
            rows.append(base); owner.append(k); col.append(-1)
            if perturb is not None:
                for j, idx in enumerate([0, 1, 2, 3, 4 + 2 * k, 5 + 2 * k]):
                    pr = base.copy()
                    pr[j] += perturb[idx]
                    rows.append(pr); owner.append(k); col.append(idx)
        return np.array(rows), np.array(owner), col

    def resid(x):
        P, own, _ = rows_for(x)
        return np.concatenate([m - s.phi for m, s in zip(_model_phi(segments, P, own, eps), segments)])

    def jac(x):
        step = 1e-6 * np.maximum(np.abs(x), np.r_[100.0, 0.5, 5.0, 0.01, np.tile([0.1, 1.0], nseg)])
        P, own, col = rows_for(x, perturb=step)
        mod = _model_phi(segments, P, own, eps)
        J = np.zeros((sum(len(s.t) for s in segments), len(x)))
        off = 0
        r = 0
        for k, s in enumerate(segments):
            n = len(s.t)
            base = mod[r]
            r += 1
            for _ in range(6):
                idx = col[r]
                J[off:off + n, idx] = (mod[r] - base) / step[idx]
                r += 1
            off += n
        return J

    x0 = [w_init ** 2, 0.2, 2.0, phi0_init]
    for s in segments:
        x0 += [float(s.phi[0]), float((s.phi[3] - s.phi[0]) / (s.t[3] - s.t[0]))]
    x0 = np.array(x0)
    lb = np.r_[1.0, 0.0, 0.0, phi0_init - 0.5, np.tile([-50.0, -60.0], nseg)]
    ub = np.r_[1e4, 50.0, 500.0, phi0_init + 0.5, np.tile([50.0, 60.0], nseg)]
    x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)
    xs = np.r_[100.0, 0.5, 5.0, 0.01, np.tile([0.1, 1.0], nseg)]
    sol = least_squares(resid, x0, jac=jac, bounds=(lb, ub), x_scale=xs, method="trf",
                        ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=100)
    x = sol.x
    n = len(sol.fun)
    p = len(x)
    rss = float(np.sum(sol.fun ** 2))
    s2 = rss / max(n - p, 1)
    J = sol.jac
    cov = np.linalg.pinv(J.T @ J) * s2
    sig = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    w2, bI, muI, phi0, y0 = unpack(x)
    w2s = float(sig[0])
    omega = math.sqrt(w2)
    corr = float(cov[1, 2] / (sig[1] * sig[2])) if sig[1] > 0 and sig[2] > 0 else float("nan")
    amps = [s.amplitude(phi0) for s in segments]
    span = float(max(amps) / max(min(amps), 1e-9))

    # per-segment omega: refit (w2_k, initial state_k) with friction and phi0 fixed
    def rows_seg(z, perturb=None):
        rows, own, col = [], [], []
        for k in range(nseg):
            base = np.array([z[k], bI, muI, phi0, z[nseg + 2 * k], z[nseg + 2 * k + 1]])
            rows.append(base); own.append(k); col.append(-1)
            if perturb is not None:
                for j, idx in ((0, k), (4, nseg + 2 * k), (5, nseg + 2 * k + 1)):
                    pr = base.copy(); pr[j] += perturb[idx]
                    rows.append(pr); own.append(k); col.append(idx)
        return np.array(rows), np.array(own), col

    def r_seg(z):
        P, own, _ = rows_seg(z)
        return np.concatenate([m - s.phi for m, s in zip(_model_phi(segments, P, own, eps), segments)])

    def j_seg(z):
        step = 1e-6 * np.maximum(np.abs(z), np.r_[np.full(nseg, 100.0), np.tile([0.1, 1.0], nseg)])
        P, own, col = rows_seg(z, step)
        mod = _model_phi(segments, P, own, eps)
        Jz = np.zeros((sum(len(s.t) for s in segments), len(z)))
        off = r = 0
        for k, s in enumerate(segments):
            nk = len(s.t); base = mod[r]; r += 1
            for _ in range(3):
                idx = col[r]
                Jz[off:off + nk, idx] = (mod[r] - base) / step[idx]
                r += 1
            off += nk
        return Jz

    z0 = np.r_[np.full(nseg, w2), y0.reshape(-1)]
    zsol = least_squares(r_seg, z0, jac=j_seg, x_scale=np.r_[np.full(nseg, 100.0), np.tile([0.1, 1.0], nseg)],
                         method="trf", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=50)
    seg_omega = [float(math.sqrt(max(v, 0.0))) for v in zsol.x[:nseg]]

    return FitResult(
        omega0_radps=omega, omega0_sigma=float(0.5 * w2s / omega),
        w2=float(w2), w2_sigma=w2s,
        b_over_I=float(bI), b_over_I_sigma=float(sig[1]),
        mu_over_I=float(muI), mu_over_I_sigma=float(sig[2]),
        phi0_rad=float(phi0), phi0_sigma_rad=float(sig[3]),
        residual_rms_rad=float(math.sqrt(rss / n)), n_samples=int(n), n_segments=nseg,
        segment_amplitudes_rad=[float(a) for a in amps], segment_omega_radps=seg_omega,
        amplitude_span=span, b_mu_degenerate=bool(span < degenerate_span),
        b_mu_correlation=corr, success=bool(sol.success),
    )


def zero_counts_from_fit(fit_or_phi0) -> int:
    """Hanging-equilibrium count from the fitted ``phi0`` (NOT the first sample at
    rest: the Coulomb dead-band is ~2 deg wide)."""
    phi0 = fit_or_phi0.phi0_rad if hasattr(fit_or_phi0, "phi0_rad") else float(fit_or_phi0)
    return int(round(phi0 / RAD_PER_COUNT))


SIGN_PUSH_DIRECTION = "base_+X"
SIGN_PUSH_NOTE = "at Goal 1 this is toward the robot base"


def decide_sign_push(t_s, push_counts, d_tipx_dtheta_sim: float, *,
                     min_counts: float = 150.0, hold_s: float = 0.5,
                     hold_ptp_counts: float = 100.0,
                     rest_s: float = 0.5, rest_ptp_counts: float = 30.0) -> dict:
    """Decide the encoder sign from a slow push of the rod tip toward base-frame +X
    that the operator HOLDS.

    Uses the FIRST excursion beyond ``min_counts`` that is held (stays on that side
    above the threshold for >= ``hold_s`` with counts p-p <= ``hold_ptp_counts``,
    i.e. low angular rate). Refuses (ValueError) if: the rod was not at rest for the
    first ``rest_s`` seconds; no held excursion exists; an excursion above threshold
    on the OPPOSITE side occurs before the hold, or the opposite side is itself held
    (ambiguous push direction). A bigger swing AFTER the held push is ignored.
    Returns dict(sign, direction, note, t_start_s, held_s, counts)."""
    t = np.asarray(t_s, dtype=float)
    c = np.asarray(push_counts, dtype=float)
    if len(t) != len(c) or len(c) < 10:
        raise ValueError("sign log too short / time and counts differ in length")
    if d_tipx_dtheta_sim == 0.0:
        raise ValueError("d(tip_x)/d(theta) is zero in sim: hinge is perpendicular to world X")
    t = t - t[0]
    n_rest = int(np.searchsorted(t, rest_s))
    if t[-1] < rest_s or n_rest < 2:
        raise ValueError("sign log shorter than the rest window; cannot confirm the rod started at rest")
    rest = c[:n_rest]
    if float(np.ptp(rest)) > rest_ptp_counts:
        raise ValueError(f"rod not at rest at the start of the sign log (first {rest_s:.1f} s spans "
                         f"{np.ptp(rest):.0f} counts > {rest_ptp_counts:.0f}); let it hang still, then push")
    d = c - float(np.median(rest))
    above = np.abs(d) >= min_counts
    side = np.sign(d)
    if not above.any():
        raise ValueError(f"no push: max excursion {np.abs(d).max():.0f} counts < {min_counts:.0f}")
    runs, i, n = [], 0, len(d)
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1] and side[j + 1] == side[i]:
                j += 1
            runs.append((i, j, int(side[i])))
            i = j + 1
        else:
            i += 1

    def held_window(i0, i1):
        for j in range(i0, i1 + 1):
            k = int(np.searchsorted(t, t[j] + hold_s))
            if k > i1:
                return None
            if np.ptp(c[j:k + 1]) <= hold_ptp_counts:
                e = k
                while e + 1 <= i1 and np.ptp(c[j:e + 2]) <= hold_ptp_counts:
                    e += 1
                return j, e
        return None

    for idx, (i0, i1, sd) in enumerate(runs):
        w = held_window(i0, i1)
        if w is None:
            continue
        if any(r[2] != sd for r in runs[:idx]):
            raise ValueError("ambiguous push: the log shows an excursion above threshold on the "
                             "opposite side BEFORE the hold; push slowly one way (toward base +X) and hold")
        if any(r[2] != sd and held_window(r[0], r[1]) is not None for r in runs[idx + 1:]):
            raise ValueError("ambiguous push: held excursions on BOTH sides; push only toward base +X")
        j, e = w
        delta = float(np.median(d[j:e + 1]))
        sign = 1 if (delta > 0) == (d_tipx_dtheta_sim > 0) else -1
        return {"sign": sign, "direction": SIGN_PUSH_DIRECTION, "note": SIGN_PUSH_NOTE,
                "t_start_s": float(t[i0]), "held_s": float(t[e] - t[j]), "counts": delta}
    raise ValueError(f"no HELD push: no excursion beyond {min_counts:.0f} counts stayed on one side "
                     f"for >= {hold_s:.1f} s with low rate; push the rod tip toward base +X and hold it")


def decide_sign(push_counts: np.ndarray, d_tipx_dtheta_sim: float, *, t_s=None,
                min_counts: float = 150.0, **kw) -> int:
    """+1 if the encoder count change on a held push toward world +X has the same sign as
    the sim's d(tip_x)/d(theta) at hanging, else -1. See ``decide_sign_push``."""
    if t_s is None:  # assume the 1 kHz encoder stream
        t_s = np.arange(len(push_counts)) * 1e-3
    return int(decide_sign_push(t_s, push_counts, d_tipx_dtheta_sim,
                                min_counts=min_counts, **kw)["sign"])


def absolute_friction(fit: FitResult, i_pivot_kgm2: float) -> dict:
    """b [N m s/rad] and mu [N m] given an inertia, plus the Coulomb dead-band angle
    asin(mu*I/mgr) = asin(mu / (w2*I)) -- note mgr = w2*I."""
    b = fit.b_over_I * i_pivot_kgm2
    mu = fit.mu_over_I * i_pivot_kgm2
    mgr = fit.w2 * i_pivot_kgm2
    db = math.asin(min(1.0, mu / mgr)) if mgr > 0 else float("nan")
    return {"b_nms_per_rad": b, "mu_nm": mu, "mgr_nm": mgr, "deadband_rad": db,
            "deadband_deg": math.degrees(db)}
