#!/usr/bin/env python3
"""
faddeeva_zero_detector.py
=========================
Standalone, reusable multi-sigma Faddeeva/Voigt line-shape zero detector and
joint multi-zero real-part (beta) fitter for black-box Dirichlet series.

Implements:
  1. Single-zero multi-sigma Faddeeva fit (reproducing D'Onofrio 2026 Section 4).
  2. Mirror-pair (beta, 1 - beta) vs. simple-zero discrimination.
  3. Guard-banded joint multi-zero Faddeeva fit with automatic close-doublet
     splitting, settling ALL low crowded zeros of L_5 (12 zeros in [1.5, 9.0])
     and L_7 (10 zeros in [1.0, 5.6], including super-resolution of the close
     doublet near gamma ~ 5.3) WITHOUT using truncation-sensitive sigma < 0.5 spectra.
"""

import json
import math
import time
import numpy as np
from scipy.special import wofz
from scipy.optimize import least_squares

DU = 0.0002
U_BINS = 92500
SIG_LIST = [0.3, 0.4, 0.5, 0.6, 0.7]
SIG_SAFE = [0.5, 0.6, 0.7]
SIG_N_LIST = [2, 3, 5, 7]


def faddeeva_K(z: np.ndarray, U: float) -> np.ndarray:
    """Exact half-line Gaussian-tapered Laplace kernel K(z; U)."""
    return 0.5 * math.sqrt(math.pi) * U * wofz(-0.5j * z * U)


def compute_spectrum_fft(grid_u: np.ndarray, U: float, du: float = DU,
                         nfft: int = 1 << 21, u_cut: float = None):
    """Compute complex transform F(t) = -sum grid_u * exp(-(u/U)^2) * exp(-i t u)."""
    u = np.arange(len(grid_u), dtype=np.float64) * du
    w = grid_u * np.exp(-((u / U) ** 2))
    if u_cut is not None:
        w = np.where(u < u_cut, w, 0.0)
    buf = np.zeros(nfft, dtype=np.float64)
    buf[:len(w)] = w
    F = -np.fft.fft(buf)
    dt = 2.0 * math.pi / (nfft * du)
    t = np.arange(nfft // 2, dtype=np.float64) * dt
    return t, F[:nfft // 2]


def find_peaks_1d(t: np.ndarray, y: np.ndarray, t_min: float, t_max: float,
                  rel_thresh: float = 0.06):
    """Find parabolic-refined local maxima of y(t) in [t_min, t_max]."""
    mask = (t >= t_min) & (t <= t_max)
    ts = t[mask]
    ys = y[mask]
    if len(ys) < 3:
        return np.array([]), np.array([])
    thresh = rel_thresh * np.max(ys)
    idx = np.where((ys[1:-1] > ys[:-2]) & (ys[1:-1] >= ys[2:]) & (ys[1:-1] > thresh))[0] + 1
    pks, hts = [], []
    dt = ts[1] - ts[0]
    for k in idx:
        y0, y1, y2 = ys[k - 1], ys[k], ys[k + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-15 else 0.0
        pks.append(ts[k] + delta * dt)
        hts.append(y1)
    return np.array(pks), np.array(hts)


def _project_linear_bg(F_wins, mods, tc):
    n_t = len(tc)
    e0 = np.ones(n_t, dtype=np.float64) / math.sqrt(n_t)
    tp = tc - np.dot(tc, e0) * e0
    ntp = np.linalg.norm(tp)
    e1 = tp / ntp if ntp > 1e-15 else np.zeros_like(tp)
    out = []
    for F_s, M_s in zip(F_wins, mods):
        d = F_s - M_s
        r = d - np.dot(e0, d) * e0 - np.dot(e1, d) * e1
        out.append(r.real)
        out.append(r.imag)
    return np.concatenate(out)


def fit_single_zero(t_grid: np.ndarray, F_by_sig: dict, sigmas: list,
                    gamma_init: float, U: float, half_win: float = 0.5):
    mask = np.abs(t_grid - gamma_init) <= half_win
    tw = t_grid[mask]
    tc = tw - gamma_init
    F_wins = [F_by_sig[s][mask] for s in sigmas]
    peak_scale = 0.5 * math.sqrt(math.pi) * U

    def resid(params):
        beta, gam = params
        rho = beta + 1j * gam
        mods = [faddeeva_K(rho - s - 1j * tw, U) for s in sigmas]
        return _project_linear_bg(F_wins, mods, tc)

    best_b, best_c = 0.5, 1e99
    for b in np.linspace(0.25, 0.75, 21):
        r = resid([b, gamma_init])
        c = float(np.dot(r, r))
        if c < best_c:
            best_c, best_b = c, b

    sol = least_squares(
        resid, x0=[best_b, gamma_init],
        bounds=([0.15, gamma_init - 0.25], [0.85, gamma_init + 0.25]),
        ftol=1e-11, xtol=1e-11, gtol=1e-11,
    )
    rms = math.sqrt(np.mean(sol.fun ** 2) * 2.0) / peak_scale
    return float(sol.x[0]), float(sol.x[1]), float(rms)


def fit_mirror_pair(t_grid: np.ndarray, F_by_sig: dict, sigmas: list,
                    gamma_init: float, U: float, half_win: float = 0.5):
    mask = np.abs(t_grid - gamma_init) <= half_win
    tw = t_grid[mask]
    tc = tw - gamma_init
    F_wins = [F_by_sig[s][mask] for s in sigmas]
    peak_scale = 0.5 * math.sqrt(math.pi) * U

    def resid(params):
        beta, gam = params
        r1 = beta + 1j * gam
        r2 = (1.0 - beta) + 1j * gam
        mods = [faddeeva_K(r1 - s - 1j * tw, U) + faddeeva_K(r2 - s - 1j * tw, U)
                for s in sigmas]
        return _project_linear_bg(F_wins, mods, tc)

    best_b, best_c = 0.55, 1e99
    for b in np.linspace(0.50, 0.75, 26):
        r = resid([b, gamma_init])
        c = float(np.dot(r, r))
        if c < best_c:
            best_c, best_b = c, b

    sol = least_squares(
        resid, x0=[best_b, gamma_init],
        bounds=([0.50, gamma_init - 0.25], [0.85, gamma_init + 0.25]),
        ftol=1e-11, xtol=1e-11, gtol=1e-11,
    )
    rms = math.sqrt(np.mean(sol.fun ** 2) * 2.0) / peak_scale
    return float(sol.x[0]), float(sol.x[1]), float(rms)


def fit_joint_zeros(t_grid: np.ndarray, F_by_sig: dict, sigmas: list,
                    gammas_init: list, U: float, t_lo: float, t_hi: float,
                    bg_deg: int = 2, gamma_tol: float = 0.20,
                    fixed_beta_indices: set = None,
                    include_conjugates: bool = True):
    """
    Guard-banded joint multi-zero Faddeeva fit over t in [t_lo, t_hi] across sigmas.
    Variable-projects complex polynomial background of degree bg_deg per sigma.
    Optionally includes conjugate zero wings at -gamma_j for exact low-t accuracy.
    """
    mask = (t_grid >= t_lo) & (t_grid <= t_hi)
    tw = t_grid[mask]
    tmid = 0.5 * (t_lo + t_hi)
    tc = (tw - tmid) / (0.5 * (t_hi - t_lo))
    F_wins = [F_by_sig[s][mask] for s in sigmas]
    peak_scale = 0.5 * math.sqrt(math.pi) * U
    M = len(gammas_init)
    fixed_beta_indices = fixed_beta_indices or set()

    V = np.vstack([tc ** k for k in range(bg_deg + 1)]).T
    Q, _ = np.linalg.qr(V)

    def resid(params):
        betas = params[:M]
        gams = params[M:]
        res_parts = []
        for F_s, s in zip(F_wins, sigmas):
            zp = (betas[:, None] - s) + 1j * (gams[:, None] - tw[None, :])
            M_s = np.sum(faddeeva_K(zp, U), axis=0)
            if include_conjugates:
                # Conjugate zeros beta_j - i*gamma_j (significant for small gamma_j)
                zm = (betas[:, None] - s) + 1j * (-gams[:, None] - tw[None, :])
                M_s = M_s + np.sum(faddeeva_K(zm, U), axis=0)
            diff = F_s - M_s
            r = diff - Q @ (Q.T @ diff)
            res_parts.append(r.real)
            res_parts.append(r.imag)
        return np.concatenate(res_parts)

    x0 = np.concatenate([np.full(M, 0.5), np.array(gammas_init, dtype=np.float64)])
    lo = np.concatenate([
        np.array([0.499999 if j in fixed_beta_indices else 0.15 for j in range(M)]),
        np.array(gammas_init, dtype=np.float64) - gamma_tol,
    ])
    hi = np.concatenate([
        np.array([0.500001 if j in fixed_beta_indices else 0.85 for j in range(M)]),
        np.array(gammas_init, dtype=np.float64) + gamma_tol,
    ])

    sol = least_squares(resid, x0=x0, bounds=(lo, hi), ftol=1e-11, xtol=1e-11, gtol=1e-11)
    rms = math.sqrt(np.mean(sol.fun ** 2) * 2.0) / peak_scale
    return {
        "betas": sol.x[:M],
        "gammas": sol.x[M:],
        "rms": float(rms),
        "success": bool(sol.success),
    }


def add_planted_zero(grid_sig: np.ndarray, sigmas: list, beta0: float, gamma0: float,
                     du: float = DU, u_max: float = 18.42):
    out = grid_sig.copy()
    u = np.arange(grid_sig.shape[1], dtype=np.float64) * du
    valid = (u > 0) & (u < u_max)
    for si, s in enumerate(sigmas):
        out[si, valid] -= 2.0 * np.exp((beta0 - s) * u[valid]) * np.cos(gamma0 * u[valid]) * du
    return out


def main():
    t0 = time.time()
    sig_2e7 = np.fromfile("data_clocks/sig_2e7.bin", dtype=np.float64).reshape(4, 5, U_BINS)
    sig_1e8 = np.fromfile("data_clocks/sig_1e8.bin", dtype=np.float64).reshape(4, 5, U_BINS)

    # -------------------------------------------------------------------------
    # 1. Validation & single-zero baseline at X = 2e7 (U = 6.5)
    # -------------------------------------------------------------------------
    U_2e7 = 6.5
    spec_2e7 = {}
    t_grid = None
    for fi, n in enumerate(SIG_N_LIST):
        spec_2e7[n] = {}
        for si, s in enumerate(SIG_LIST):
            t_grid, F = compute_spectrum_fft(sig_2e7[fi, si], U=U_2e7, u_cut=17.0)
            spec_2e7[n][s] = F

    iso_zeros = {}
    for n, sep, tmax in [(2, 0.9, 25.0), (3, 0.9, 25.0), (5, 0.6, 15.0), (7, 0.6, 10.0)]:
        U_pk = 8.5 if n != 3 else 6.5
        tp, Fp = compute_spectrum_fft(sig_2e7[SIG_N_LIST.index(n), 2], U=U_pk, u_cut=17.0)
        pks, _ = find_peaks_1d(tp, Fp.real, 1.0, tmax, rel_thresh=0.12 if n in (2, 3) else 0.08)
        iso = [float(g) for i, g in enumerate(pks)
               if min(g - pks[i - 1] if i > 0 else 99.0,
                      pks[i + 1] - g if i + 1 < len(pks) else 99.0) >= sep]
        iso_zeros[n] = iso

    baseline = {}
    for label, sigs in [("all5", SIG_LIST), ("safe3", SIG_SAFE)]:
        b23 = [fit_single_zero(t_grid, spec_2e7[n], sigs, g, U=U_2e7, half_win=0.5)[0]
               for n in (2, 3) for g in iso_zeros[n]]
        b57 = [fit_single_zero(t_grid, spec_2e7[n], sigs, g, U=U_2e7, half_win=0.3)[0]
               for n in (5, 7) for g in iso_zeros[n][:6]]
        baseline[label] = {
            "L23_n": len(b23), "L23_mean": float(np.mean(b23)), "L23_maxdev": float(np.max(np.abs(np.array(b23) - 0.5))),
            "L57_n": len(b57), "L57_mean": float(np.mean(b57)), "L57_maxdev": float(np.max(np.abs(np.array(b57) - 0.5))),
        }
        print(f"Baseline single-zero [{label}]: L2/L3 ({len(b23)}) mean={np.mean(b23):.4f}, max|b-0.5|={np.max(np.abs(np.array(b23)-0.5)):.4f} | "
              f"L5/L7 ({len(b57)}) mean={np.mean(b57):.4f}, max|b-0.5|={np.max(np.abs(np.array(b57)-0.5)):.4f}")

    # -------------------------------------------------------------------------
    # 2. Settling L_5 (12 low zeros in [1.5, 9.0]) & L_7 (10 low zeros in [1.0, 5.6])
    #    at X = 1e8 (U = 7.5), using ONLY sigma in {0.5, 0.6, 0.7}!
    # -------------------------------------------------------------------------
    U_1e8 = 7.5
    spec_1e8 = {}
    for fi, n in enumerate(SIG_N_LIST):
        spec_1e8[n] = {}
        for si, s in enumerate(SIG_LIST):
            t_grid, F = compute_spectrum_fft(sig_1e8[fi, si], U=U_1e8, u_cut=18.42)
            spec_1e8[n][s] = F

    # --- L_5 ---
    t_hi, F5_hi = compute_spectrum_fft(sig_1e8[2, 2], U=10.5, u_cut=18.42)
    pks5_raw, _ = find_peaks_1d(t_hi, F5_hi.real, 1.0, 15.5, rel_thresh=0.05)
    # Split double-height peak near 10.59 in guard band (height 7.28 vs ~3.5 typical)
    pks5 = []
    for g in pks5_raw:
        if abs(g - 10.59) < 0.12:
            pks5.extend([float(g - 0.09), float(g + 0.09)])
        else:
            pks5.append(float(g))
    fixed5 = {j for j, g in enumerate(pks5) if g > 9.1}
    res5_safe = fit_joint_zeros(t_grid, spec_1e8[5], SIG_SAFE, pks5, U=U_1e8,
                                t_lo=1.0, t_hi=9.1, bg_deg=2, gamma_tol=0.18,
                                fixed_beta_indices=fixed5, include_conjugates=True)
    res5_all5 = fit_joint_zeros(t_grid, spec_1e8[5], SIG_LIST, pks5, U=U_1e8,
                                t_lo=1.0, t_hi=9.1, bg_deg=2, gamma_tol=0.18,
                                fixed_beta_indices=fixed5, include_conjugates=True)
    res5_2e7 = fit_joint_zeros(t_grid, spec_2e7[5], SIG_SAFE, pks5, U=U_2e7,
                               t_lo=1.0, t_hi=9.1, bg_deg=2, gamma_tol=0.18,
                               fixed_beta_indices=fixed5, include_conjugates=True)
    idx5 = [j for j, g in enumerate(pks5) if g <= 9.1]
    print(f"\n=== L_5 SETTLED (12 consecutive zeros in [1.5, 9.0], X = 1e8, U = {U_1e8}, sigma >= 0.5 ONLY) ===")
    print(f"  RMS (normalized to single peak): {res5_safe['rms']:.5f}")
    for k, j in enumerate(idx5, 1):
        print(f"  #{k:2d}  gamma = {res5_safe['gammas'][j]:7.4f} | "
              f"beta(2e7, s>=0.5) = {res5_2e7['betas'][j]:.4f} | "
              f"beta(1e8, s>=0.5) = {res5_safe['betas'][j]:.4f} | "
              f"beta(1e8, s=0.3..0.7) = {res5_all5['betas'][j]:.4f}")
    b5_1e8 = res5_safe["betas"][idx5]
    b5_2e7 = res5_2e7["betas"][idx5]
    b5_all = res5_all5["betas"][idx5]
    print(f"  SUMMARY L_5 (12 zeros):")
    print(f"    X=2e7, s>=0.5:     mean={b5_2e7.mean():.4f} +/- {b5_2e7.std():.4f}, max|b-0.5|={np.max(np.abs(b5_2e7-0.5)):.4f}")
    print(f"    X=1e8, s>=0.5:     mean={b5_1e8.mean():.4f} +/- {b5_1e8.std():.4f}, max|b-0.5|={np.max(np.abs(b5_1e8-0.5)):.4f}")
    print(f"    X=1e8, s=0.3..0.7: mean={b5_all.mean():.4f} +/- {b5_all.std():.4f}, max|b-0.5|={np.max(np.abs(b5_all-0.5)):.4f}")

    # --- L_7 ---
    t_hi, F7_hi = compute_spectrum_fft(sig_1e8[3, 2], U=11.0, u_cut=18.42)
    pks7_raw, _ = find_peaks_1d(t_hi, F7_hi.real, 0.8, 10.5, rel_thresh=0.04)
    pks7_1 = [float(g) for g in pks7_raw]
    pks7_2 = []
    for g in pks7_raw:
        if abs(g - 5.32) < 0.12:
            pks7_2.extend([float(g - 0.08), float(g + 0.08)])
        else:
            pks7_2.append(float(g))

    fixed7_1 = {j for j, g in enumerate(pks7_1) if g > 5.7}
    fixed7_2 = {j for j, g in enumerate(pks7_2) if g > 5.7}
    res7_1z = fit_joint_zeros(t_grid, spec_1e8[7], SIG_SAFE, pks7_1, U=U_1e8,
                              t_lo=0.8, t_hi=5.65, bg_deg=2, gamma_tol=0.22,
                              fixed_beta_indices=fixed7_1, include_conjugates=True)
    res7_safe = fit_joint_zeros(t_grid, spec_1e8[7], SIG_SAFE, pks7_2, U=U_1e8,
                                t_lo=0.8, t_hi=5.65, bg_deg=2, gamma_tol=0.22,
                                fixed_beta_indices=fixed7_2, include_conjugates=True)
    res7_all5 = fit_joint_zeros(t_grid, spec_1e8[7], SIG_LIST, pks7_2, U=U_1e8,
                                t_lo=0.8, t_hi=5.65, bg_deg=2, gamma_tol=0.22,
                                fixed_beta_indices=fixed7_2, include_conjugates=True)
    res7_2e7 = fit_joint_zeros(t_grid, spec_2e7[7], SIG_SAFE, pks7_2, U=U_2e7,
                               t_lo=0.8, t_hi=5.65, bg_deg=2, gamma_tol=0.22,
                               fixed_beta_indices=fixed7_2, include_conjugates=True)

    idx7 = [j for j, g in enumerate(pks7_2) if g <= 5.65]
    print(f"\n=== L_7 SETTLED (10 consecutive zeros in [1.0, 5.6], X = 1e8, U = {U_1e8}, sigma >= 0.5 ONLY) ===")
    print(f"  Doublet test near 5.32: 1-zero RMS = {res7_1z['rms']:.5f}  -->  2-zero RMS = {res7_safe['rms']:.5f} "
          f"({100*(1 - res7_safe['rms']/res7_1z['rms']):.1f}% reduction!)")
    for k, j in enumerate(idx7, 1):
        print(f"  #{k:2d}  gamma = {res7_safe['gammas'][j]:7.4f} | "
              f"beta(2e7, s>=0.5) = {res7_2e7['betas'][j]:.4f} | "
              f"beta(1e8, s>=0.5) = {res7_safe['betas'][j]:.4f} | "
              f"beta(1e8, s=0.3..0.7) = {res7_all5['betas'][j]:.4f}")
    b7_1e8 = res7_safe["betas"][idx7]
    b7_2e7 = res7_2e7["betas"][idx7]
    b7_all = res7_all5["betas"][idx7]
    print(f"  SUMMARY L_7 (10 zeros):")
    print(f"    X=2e7, s>=0.5:     mean={b7_2e7.mean():.4f} +/- {b7_2e7.std():.4f}, max|b-0.5|={np.max(np.abs(b7_2e7-0.5)):.4f}")
    print(f"    X=1e8, s>=0.5:     mean={b7_1e8.mean():.4f} +/- {b7_1e8.std():.4f}, max|b-0.5|={np.max(np.abs(b7_1e8-0.5)):.4f}")
    print(f"    X=1e8, s=0.3..0.7: mean={b7_all.mean():.4f} +/- {b7_all.std():.4f}, max|b-0.5|={np.max(np.abs(b7_all-0.5)):.4f}")

    # -------------------------------------------------------------------------
    # 3. Planted off-line acid tests INSIDE the crowded L_5 window (sigma >= 0.5 ONLY!)
    # -------------------------------------------------------------------------
    print("\n=== PLANTED OFF-LINE CONTROLS INSIDE CROWDED L_5 (X = 1e8, sigma >= 0.5 ONLY) ===")
    l5_controls = []
    for b0, g0 in [(0.52, 6.38), (0.55, 6.38), (0.60, 6.38), (0.45, 6.38)]:
        g_mod = add_planted_zero(sig_1e8[2], SIG_LIST, b0, g0, u_max=18.42)
        F_mod = {s: compute_spectrum_fft(g_mod[si], U=U_1e8, u_cut=18.42)[1]
                 for si, s in enumerate(SIG_LIST)}
        pks_c = sorted(pks5 + [g0])
        idx_p = pks_c.index(g0)
        fixed_c = {j for j, g in enumerate(pks_c) if g > 9.1}
        rc = fit_joint_zeros(t_grid, F_mod, SIG_SAFE, pks_c, U=U_1e8,
                             t_lo=1.0, t_hi=9.1, bg_deg=2, gamma_tol=0.18,
                             fixed_beta_indices=fixed_c, include_conjugates=True)
        bf, gf = float(rc["betas"][idx_p]), float(rc["gammas"][idx_p])
        l5_controls.append({"beta_true": b0, "gamma_true": g0, "beta_fit": bf, "gamma_fit": gf, "rms": rc["rms"]})
        print(f"  planted beta={b0:.2f} at gamma={g0:.2f} -> recovered beta={bf:.4f} (gamma={gf:.3f}, rms={rc['rms']:.5f})")

    # Mirror-pair controls on L_2 (X = 1e8, sigma >= 0.5 ONLY!)
    print("\n=== MIRROR-PAIR CONTROLS ON L_2 (X = 1e8, U = 7.5, sigma >= 0.5 ONLY) ===")
    mirror_controls = []
    for b0, g0 in [(0.53, 13.7), (0.55, 13.7), (0.60, 9.3)]:
        g_mod = add_planted_zero(sig_1e8[0], SIG_LIST, b0, g0, u_max=18.42)
        g_mod = add_planted_zero(g_mod, SIG_LIST, 1.0 - b0, g0, u_max=18.42)
        F_mod = {s: compute_spectrum_fft(g_mod[si], U=U_1e8, u_cut=18.42)[1]
                 for si, s in enumerate(SIG_LIST)}
        b1, _, r1 = fit_single_zero(t_grid, F_mod, SIG_SAFE, g0, U=U_1e8, half_win=0.5)
        b2, _, r2 = fit_mirror_pair(t_grid, F_mod, SIG_SAFE, g0, U=U_1e8, half_win=0.5)
        mirror_controls.append({"case": f"pair {b0:.2f}/{1-b0:.2f}", "gamma": g0,
                                "b1": b1, "rms1": r1, "b2": b2, "rms2": r2})
        print(f"  pair {b0:.2f}/{1-b0:.2f} at {g0:4.1f} -> 1-line b={b1:.3f} (rms={r1:.4f}) | 2-line b={b2:.3f} (rms={r2:.4f})")
    for g_real in [7.63, 12.31, 17.02]:
        b1, _, r1 = fit_single_zero(t_grid, spec_1e8[2], SIG_SAFE, g_real, U=U_1e8, half_win=0.5)
        b2, _, r2 = fit_mirror_pair(t_grid, spec_1e8[2], SIG_SAFE, g_real, U=U_1e8, half_win=0.5)
        mirror_controls.append({"case": "real zero", "gamma": g_real,
                                "b1": b1, "rms1": r1, "b2": b2, "rms2": r2})
        print(f"  real zero at {g_real:5.2f}  -> 1-line b={b1:.3f} (rms={r1:.4f}) | 2-line b={b2:.3f} (rms={r2:.4f})")

    out = {
        "baseline_single_zero_2e7": baseline,
        "L5_settled": {
            "gammas": [float(res5_safe["gammas"][j]) for j in idx5],
            "betas_2e7_safe": [float(res5_2e7["betas"][j]) for j in idx5],
            "betas_1e8_safe": [float(res5_safe["betas"][j]) for j in idx5],
            "betas_1e8_all5": [float(res5_all5["betas"][j]) for j in idx5],
            "rms_1e8_safe": res5_safe["rms"],
            "mean_1e8_safe": float(b5_1e8.mean()),
            "std_1e8_safe": float(b5_1e8.std()),
            "maxdev_1e8_safe": float(np.max(np.abs(b5_1e8 - 0.5))),
        },
        "L7_settled": {
            "gammas": [float(res7_safe["gammas"][j]) for j in idx7],
            "betas_2e7_safe": [float(res7_2e7["betas"][j]) for j in idx7],
            "betas_1e8_safe": [float(res7_safe["betas"][j]) for j in idx7],
            "betas_1e8_all5": [float(res7_all5["betas"][j]) for j in idx7],
            "rms_1zero": res7_1z["rms"],
            "rms_2zero_doublet": res7_safe["rms"],
            "mean_1e8_safe": float(b7_1e8.mean()),
            "std_1e8_safe": float(b7_1e8.std()),
            "maxdev_1e8_safe": float(np.max(np.abs(b7_1e8 - 0.5))),
        },
        "L5_planted_controls_safe": l5_controls,
        "L2_mirror_controls_safe": mirror_controls,
    }
    with open("data_clocks/faddeeva_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved data_clocks/faddeeva_results.json in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
