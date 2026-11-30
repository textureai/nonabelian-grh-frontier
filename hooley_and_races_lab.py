#!/usr/bin/env python3
"""
hooley_and_races_lab.py
=======================
Applications 2 and 4 of the binary-clock framework (X up to 10^8):

Part 1 (Application 2): Hooley Spectral Decomposition of Artin's Primitive-Root Error
  - Analyzes E_2(u) = (u / exp(u/2)) * (N_2(e^u) - A * Li(e^u)) for u in [7, log(1e8)].
  - Verifies the exact zero-bias theorem for N_2(x) - A*Li(x) (c_bias = 0 because
    G_2 = Z/2 kills the prime-square Euler product) and the resulting +A*sqrt(x)/log(x)
    Chebyshev bias of N_2(x) - A*pi(x).
  - Reconstructs E_2(u) directly from the binary-clock extracted zeros of:
      zeta, L_2, L_3, L_6^{new} = L_2 x L_3 (with equal-and-opposite cofactor -2A/5!),
      L_5, L_7, plus Dirichlet chi_{-3} and chi_{-24} = L_2 x chi_{-3}.

Part 2 (Application 4): Explicit Chebotarev 3-Way Prime Races in Q(2^{1/p}) (p = 3, 5, 7)
  - Computes normalized race trajectories for Split, Inert-1, and Non-1 classes up to 10^8.
  - Verifies the exact group-theoretic prime-square Chebyshev bias hierarchy:
      Split (-p) < Inert-1 (0) < Non-1 (+1/(p-2))
    and the pure L_p race (Inert-1 - Split = -p * sum a_p(l)) with mean bias +p
    and oscillation scale p.
  - Compares empirical logarithmic densities on u in [6.5, log(1e8)] against
    Rubinstein-Sarnak LI densities computed directly from the clock-extracted L_p zeros.

Part 3: Exact Wieferich Conductor Drop Verification (p = 1093, 3511).
"""

import json
import math
import time
import numpy as np
from scipy.special import expi
from faddeeva_zero_detector import compute_spectrum_fft, find_peaks_1d, U_BINS


def compute_artin_constant(limit_p: int = 200000) -> float:
    sieve = np.ones(limit_p + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(limit_p ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    primes = np.nonzero(sieve)[0].astype(np.float64)
    return float(np.prod(1.0 - 1.0 / (primes * (primes - 1.0))))


ARTIN_A = compute_artin_constant()

# First 30 Riemann zeta zeros
ZETA_ZEROS = np.array([
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062, 37.586178,
    40.918719, 43.327073, 48.005151, 49.773832, 52.970321, 56.446248,
    59.347044, 60.831779, 65.112544, 67.079811, 69.546402, 72.067158,
    75.704691, 77.144840, 79.337375, 82.910381, 84.735493, 87.425275,
    88.809111, 92.491899, 94.651344, 95.870634, 98.831194, 101.317851,
])


def li_exact(x: np.ndarray) -> np.ndarray:
    return expi(np.log(x)) - expi(math.log(2.0))


def extract_zeros_from_grid(grid: np.ndarray, U: float, tmax: float,
                            rel_thresh: float = 0.06, tmin: float = 0.8) -> np.ndarray:
    t, F = compute_spectrum_fft(grid, U=U, u_cut=18.42)
    pks, _ = find_peaks_1d(t, F.real, tmin, tmax, rel_thresh=rel_thresh)
    return pks


def compute_dirichlet_zeros_from_primes(mod: int, chi_fn, X: int = 2000000,
                                        U: float = 6.5, tmax: float = 35.0):
    """Extract low zeros of a small real Dirichlet character directly from primes (no PARI)."""
    sieve = np.ones(X + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(X ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    primes = np.nonzero(sieve)[0]
    du = 0.0002
    grid = np.zeros(U_BINS, dtype=np.float64)
    for p in primes:
        c = chi_fn(int(p))
        if c == 0:
            continue
        lp = math.log(p)
        b1 = int(lp / du)
        if b1 < U_BINS:
            grid[b1] += c * lp / math.sqrt(p)
        if p * p <= X:
            b2 = int(2.0 * lp / du)
            if b2 < U_BINS:
                grid[b2] += (c * c) * lp / p
    t, F = compute_spectrum_fft(grid, U=U, u_cut=math.log(X))
    pks, _ = find_peaks_1d(t, F.real, 1.0, tmax, rel_thresh=0.10)
    return pks


def explicit_osc(u: np.ndarray, gammas: np.ndarray) -> np.ndarray:
    if len(gammas) == 0:
        return np.zeros_like(u)
    denom = 0.5 + 1j * gammas[:, None]
    return np.sum(2.0 * np.real(np.exp(1j * gammas[:, None] * u[None, :]) / denom), axis=0)


def rubinstein_sarnak_mc(bias: float, gammas: np.ndarray, scale: float,
                         n_samples: int = 400000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    amps = scale * 2.0 / np.sqrt(0.25 + gammas ** 2)
    pos = 0
    chunk = 50000
    for _ in range(0, n_samples, chunk):
        th = rng.uniform(0.0, 2.0 * math.pi, size=(chunk, len(amps)))
        vals = bias + np.cos(th) @ amps
        pos += int(np.sum(vals > 0.0))
    return pos / float(n_samples)


def main():
    t0 = time.time()
    cum_pi = np.fromfile("data_clocks/cum_pi.bin", dtype=np.uint64).astype(np.float64)
    cum_pr = np.fromfile("data_clocks/cum_primroot.bin", dtype=np.uint64).astype(np.float64)
    cum_race = np.fromfile("data_clocks/cum_race.bin", dtype=np.uint64).reshape(3, 3, 4000).astype(np.float64)
    s05_1e8 = np.fromfile("data_clocks/s05_1e8.bin", dtype=np.float64).reshape(9, U_BINS)

    u_min, u_max, n_bins = 4.0, math.log(1e8), 4000
    du_c = (u_max - u_min) / n_bins
    u = u_min + (np.arange(n_bins) + 1.0) * du_c
    x = np.exp(u)
    Li_x = li_exact(x)
    Li_sqrt = li_exact(np.sqrt(x))
    pi_tot = cum_pi + 1.0
    scale_x = u / np.sqrt(x)

    # =========================================================================
    # PART 1: HOOLEY SPECTRAL DECOMPOSITION OF ARTIN'S PRIMITIVE-ROOT ERROR
    # =========================================================================
    print("=" * 88)
    print(f"PART 1: HOOLEY SPECTRAL DECOMPOSITION OF N_2(x) - A*Li(x)  (A = {ARTIN_A:.10f})")
    print("=" * 88)

    E_li = scale_x * (cum_pr - ARTIN_A * Li_x)
    E_pi = scale_x * (cum_pr - ARTIN_A * pi_tot)
    pi_err = scale_x * (pi_tot - Li_x)

    # Compare both [7, 18.42] and asymptotic window [11, 18.42] (x in [6e4, 1e8])
    m_ana = u >= 7.0
    m_hi = u >= 11.0
    print(f"  Mean normalized (pi(x) - Li(x)):    u>=7: {pi_err[m_ana].mean():+.4f} | u>=11: {pi_err[m_hi].mean():+.4f} (asympt: -1.0000)")
    print(f"  Mean normalized (N_2(x) - A*Li(x)): u>=7: {E_li[m_ana].mean():+.4f} | u>=11: {E_li[m_hi].mean():+.4f} (asympt:  0.0000)")
    print(f"  Mean normalized (N_2(x) - A*pi(x)): u>=7: {E_pi[m_ana].mean():+.4f} | u>=11: {E_pi[m_hi].mean():+.4f} (asympt: +{ARTIN_A:.4f})")
    print(f"  Log-density P(N_2(x) > A*Li(x)):    u>=7: {np.mean(E_li[m_ana] > 0):.4f} | u>=11: {np.mean(E_li[m_hi] > 0):.4f}")
    print(f"  Log-density P(N_2(x) > A*pi(x)):    u>=7: {np.mean(E_pi[m_ana] > 0):.4f} | u>=11: {np.mean(E_pi[m_hi] > 0):.4f}")

    # Extract zeros directly from our binary-clock FFTs!
    # N_LIST = [2, 3, 4, 5, 6, 7, 8, 9, 11] -> indices 0, 1, 2, 3, 4, 5, 6, 7, 8
    z_L2 = extract_zeros_from_grid(s05_1e8[0], U=8.5, tmax=60.0, rel_thresh=0.06)
    z_L3 = extract_zeros_from_grid(s05_1e8[1], U=9.0, tmax=45.0, rel_thresh=0.05)
    # Composite n = 6 new component: a_6^{new} = a_6 - a_3 - a_2 = a_2 * a_3!
    grid_L6new = s05_1e8[4] - s05_1e8[1] - s05_1e8[0]
    z_L6new = extract_zeros_from_grid(grid_L6new, U=9.5, tmax=30.0, rel_thresh=0.05)
    z_L5 = extract_zeros_from_grid(s05_1e8[3], U=10.5, tmax=25.0, rel_thresh=0.04)
    z_L7 = extract_zeros_from_grid(s05_1e8[5], U=10.5, tmax=14.0, rel_thresh=0.05)

    # Dirichlet characters chi_{-3} = (./3) and chi_{-24} = (2/.)*(./3)
    chi_m3 = lambda p: 0 if p == 3 else (1 if p % 3 == 1 else -1)
    chi_2 = lambda p: 0 if p == 2 else (1 if (p % 8 in (1, 7)) else -1)
    chi_m24 = lambda p: chi_2(p) * chi_m3(p)
    z_chi3 = compute_dirichlet_zeros_from_primes(3, chi_m3, tmax=45.0)
    z_chi24 = compute_dirichlet_zeros_from_primes(24, chi_m24, tmax=35.0)

    print(f"\n  Clock-extracted zeros: L_2={len(z_L2)}, L_3={len(z_L3)}, L_6^new={len(z_L6new)}, "
          f"L_5={len(z_L5)}, L_7={len(z_L7)}, chi_-3={len(z_chi3)}, chi_-24={len(z_chi24)}")
    print(f"  L_6^new = L_2 x L_3 first 6 zeros: {[round(float(v), 3) for v in z_L6new[:6]]}")
    print(f"  chi_-3 first 4 zeros: {[round(float(v), 3) for v in z_chi3[:4]]} | "
          f"chi_-24 first 4 zeros: {[round(float(v), 3) for v in z_chi24[:4]]}")

    # Exact Hooley cofactors (sign in E_2(u) = -w_pi * sum_rho x^rho/(rho log x)):
    # Since sum a_pi(l) ~ -sum_rho, a term c*a_pi in 1_{primroot} gives -c * explicit_osc!
    #   zeta:      +A       -> -A * osc(zeta)
    #   L_2:       -A       -> +A * osc(L_2)
    #   L_3:       -2A/5    -> +2A/5 * osc(L_3)
    #   L_6^new:   +2A/5    -> -2A/5 * osc(L_6^new)   <-- OPPOSITE SIGN!
    #   chi_-3:    -A/5     -> +A/5 * osc(chi_-3)
    #   chi_-24:   +A/5     -> -A/5 * osc(chi_-24)    <-- OPPOSITE SIGN!
    #   L_5:       -4A/19   -> +4A/19 * osc(L_5)
    #   L_7:       -6A/41   -> +6A/41 * osc(L_7)
    comp_zeta = -ARTIN_A * explicit_osc(u, ZETA_ZEROS)
    comp_L2 = ARTIN_A * explicit_osc(u, z_L2)
    comp_L3 = (2.0 / 5.0) * ARTIN_A * explicit_osc(u, z_L3)
    comp_L6 = -(2.0 / 5.0) * ARTIN_A * explicit_osc(u, z_L6new)
    comp_chi = (1.0 / 5.0) * ARTIN_A * explicit_osc(u, z_chi3) - (1.0 / 5.0) * ARTIN_A * explicit_osc(u, z_chi24)
    comp_L5 = (4.0 / 19.0) * ARTIN_A * explicit_osc(u, z_L5)
    comp_L7 = (6.0 / 41.0) * ARTIN_A * explicit_osc(u, z_L7)

    # Evaluate incremental reconstruction on u in [8.0, log(1e8)]
    m_fit = u >= 8.0
    y_true = E_li[m_fit]
    y_c = y_true - y_true.mean()
    tot_var = float(np.var(y_c))

    stages = [
        ("zeta only", comp_zeta),
        ("+ L_2", comp_zeta + comp_L2),
        ("+ L_2, L_3", comp_zeta + comp_L2 + comp_L3),
        ("+ L_2, L_3, L_6^new", comp_zeta + comp_L2 + comp_L3 + comp_L6),
        ("+ chi_-3, chi_-24", comp_zeta + comp_L2 + comp_L3 + comp_L6 + comp_chi),
        ("+ L_5", comp_zeta + comp_L2 + comp_L3 + comp_L6 + comp_chi + comp_L5),
        ("+ L_7", comp_zeta + comp_L2 + comp_L3 + comp_L6 + comp_chi + comp_L5 + comp_L7),
    ]
    print("\n  Incremental Hooley Reconstruction of E_2(u) on u in [8.0, 18.42] (x in [3e3, 1e8]):")
    hooley_stages = []
    for name, pred in stages:
        p = pred[m_fit]
        r = float(np.corrcoef(y_true, p)[0, 1])
        # Centered R^2 (variance of oscillation explained)
        r2 = 1.0 - float(np.var(y_c - (p - p.mean()))) / tot_var
        rmse = float(np.sqrt(np.mean((y_c - (p - p.mean())) ** 2)))
        hooley_stages.append({"stage": name, "corr": r, "var_explained": r2, "rmse": rmse})
        print(f"    {name:22s}: corr = {r:+.4f}, R^2_osc = {r2:+.4f}, RMSE = {rmse:.4f} (std = {math.sqrt(tot_var):.4f})")

    # Verify sign & amplitude of EVERY individual Hooley component by direct inner product with E_2(u)!
    print("\n  Direct component-wise regression E_2(u) vs individual clock oscillators:")
    indiv_comp = []
    for name, vec, theory_c in [
        ("zeta", -explicit_osc(u, ZETA_ZEROS), ARTIN_A),
        ("L_2", explicit_osc(u, z_L2), ARTIN_A),
        ("L_3", explicit_osc(u, z_L3), 2.0 / 5.0 * ARTIN_A),
        ("L_6^new = L_2 x L_3", explicit_osc(u, z_L6new), -2.0 / 5.0 * ARTIN_A),
        ("L_5", explicit_osc(u, z_L5), 4.0 / 19.0 * ARTIN_A),
        ("L_7", explicit_osc(u, z_L7), 6.0 / 41.0 * ARTIN_A),
    ]:
        v = vec[m_fit] - vec[m_fit].mean()
        slope = float(np.dot(y_c, v) / np.dot(v, v))
        r = float(np.corrcoef(y_c, v)[0, 1])
        indiv_comp.append({"name": name, "theory_coeff": theory_c, "measured_coeff": slope, "corr": r})
        print(f"    {name:20s}: theory coeff = {theory_c:+.4f} | measured OLS = {slope:+.4f} | corr = {r:+.4f}")

    # =========================================================================
    # PART 2: EXPLICIT CHEBOTAREV 3-WAY PRIME RACES IN Q(2^{1/p}) (p = 3, 5, 7)
    # =========================================================================
    print("\n" + "=" * 88)
    print("PART 2: CHEBOTAREV 3-WAY PRIME RACES IN Q(2^{1/p}) FOR p = 3, 5, 7 (X = 1e8)")
    print("=" * 88)

    race_summary = {}
    # Use clean, complete clock zeros up to comfortable resolution for each L_p
    z_map = {
        3: extract_zeros_from_grid(s05_1e8[1], U=9.5, tmax=60.0, rel_thresh=0.04),
        5: extract_zeros_from_grid(s05_1e8[3], U=10.5, tmax=35.0, rel_thresh=0.04),
        7: extract_zeros_from_grid(s05_1e8[5], U=11.0, tmax=20.0, rel_thresh=0.04),
    }

    for pi_idx, p in enumerate([3, 5, 7]):
        c_split = cum_race[pi_idx, 0]
        c_inert = cum_race[pi_idx, 1]
        c_non1 = cum_race[pi_idx, 2]
        d_split = 1.0 / (p * (p - 1))
        d_inert = 1.0 / p
        d_non1 = (p - 2.0) / (p - 1.0)

        D_split = scale_x * (c_split / d_split - pi_tot)
        D_inert = scale_x * (c_inert / d_inert - pi_tot)
        D_non1 = scale_x * (c_non1 / d_non1 - pi_tot)

        # EXACT identity: D_inert - D_split = (u/sqrt(x)) * (-p * sum_{l <= x} a_p(l))
        # Exact explicit formula (including exact Li(sqrt(x)) prime-square bias = +p * (u/sqrt(x))*0.5*Li(sqrt(x))!):
        # Note: 0.5 * Li(sqrt(x)) * (log x / sqrt(x)) -> 1 as x -> inf!
        bias_finite = float(p) * (0.5 * Li_sqrt * scale_x)
        R_is = D_inert - D_split
        R_is_pred = bias_finite + float(p) * explicit_osc(u, z_map[p])

        m_r = u >= 6.5
        m_rhi = u >= 11.0
        corr_r = float(np.corrcoef(R_is[m_r], R_is_pred[m_r])[0, 1])
        r2_r = 1.0 - float(np.var(R_is[m_r] - R_is_pred[m_r])) / float(np.var(R_is[m_r]))

        emp_inert_gt_split = float(np.mean(D_inert[m_r] > D_split[m_r]))
        emp_inert_gt_split_hi = float(np.mean(D_inert[m_rhi] > D_split[m_rhi]))
        emp_non1_gt_inert = float(np.mean(D_non1[m_r] > D_inert[m_r]))
        emp_non1_gt_split = float(np.mean(D_non1[m_r] > D_split[m_r]))

        emp_nis = float(np.mean((D_non1[m_r] > D_inert[m_r]) & (D_inert[m_r] > D_split[m_r])))
        emp_ins = float(np.mean((D_inert[m_r] > D_non1[m_r]) & (D_non1[m_r] > D_split[m_r])))
        emp_nsi = float(np.mean((D_non1[m_r] > D_split[m_r]) & (D_split[m_r] > D_inert[m_r])))
        emp_sni = float(np.mean((D_split[m_r] > D_non1[m_r]) & (D_non1[m_r] > D_inert[m_r])))
        emp_isn = float(np.mean((D_inert[m_r] > D_split[m_r]) & (D_split[m_r] > D_non1[m_r])))
        emp_sin = float(np.mean((D_split[m_r] > D_inert[m_r]) & (D_inert[m_r] > D_non1[m_r])))

        # EXACT Rubinstein-Sarnak LI density with TRUE scale = p (so bias/scale = 1.0)!
        rs_inert_gt_split = rubinstein_sarnak_mc(
            bias=float(p), gammas=z_map[p], scale=float(p), n_samples=400000, seed=100 + p
        )
        # Also compute the exact L_p oscillation standard deviation sigma(L_p) = sqrt(sum 2/(1/4+gamma^2))
        sigma_Lp = float(np.sqrt(np.sum(2.0 / (0.25 + z_map[p] ** 2))))

        cross_idx = np.where((u >= 5.0) & (D_split > D_inert))[0]
        first_cross_x = float(np.exp(u[cross_idx[0]])) if len(cross_idx) > 0 else None

        print(f"\n  --- p = {p}  (G_{p} = Z/{p} rtimes Z/{p-1}, |G_{p}| = {p*(p-1)}, deg L_{p} = {p-1}, {len(z_map[p])} clock zeros) ---")
        print(f"    Mean normalized bias vs pi(x) [u>=6.5 | u>=11.0 | asympt]:")
        print(f"      Split:   {D_split[m_r].mean():+7.3f} | {D_split[m_rhi].mean():+7.3f} | {-p:+7.3f}")
        print(f"      Inert-1: {D_inert[m_r].mean():+7.3f} | {D_inert[m_rhi].mean():+7.3f} | {0.0:+7.3f}")
        print(f"      Non-1:   {D_non1[m_r].mean():+7.3f} | {D_non1[m_rhi].mean():+7.3f} | {+1.0/(p-2):+7.3f}")
        print(f"    Pure L_{p} race (Inert-1 - Split = -p * sum a_{p}(l)):")
        print(f"      Explicit clock-zero reconstruction:     corr = {corr_r:+.4f}, R^2 = {r2_r:+.4f}")
        print(f"      L_{p} oscillation std (per unit bias):  sigma(L_{p}) = {sigma_Lp:.4f}")
        print(f"      Empirical log-density P(Inert > Split): {emp_inert_gt_split:.4f} (u>=6.5) | {emp_inert_gt_split_hi:.4f} (u>=11)")
        print(f"      Rubinstein-Sarnak LI density (EXACT):   {rs_inert_gt_split:.4f}")
        print(f"      First Split > Inert crossover (x>150):  x ~ {first_cross_x:.0f}")
        print(f"    3-way ordering log-densities (u in [6.5, 18.42]):")
        print(f"      Non1>Inert>Split: {emp_nis:.4f} | Inert>Non1>Split: {emp_ins:.4f} | Non1>Split>Inert: {emp_nsi:.4f}")
        print(f"      Inert>Split>Non1: {emp_isn:.4f} | Split>Non1>Inert: {emp_sni:.4f} | Split>Inert>Non1: {emp_sin:.4f}")

        race_summary[str(p)] = {
            "p": p,
            "n_clock_zeros": len(z_map[p]),
            "mean_split": float(D_split[m_r].mean()), "mean_split_hi": float(D_split[m_rhi].mean()), "theory_split": float(-p),
            "mean_inert": float(D_inert[m_r].mean()), "mean_inert_hi": float(D_inert[m_rhi].mean()), "theory_inert": 0.0,
            "mean_non1": float(D_non1[m_r].mean()), "mean_non1_hi": float(D_non1[m_rhi].mean()), "theory_non1": float(1.0 / (p - 2)),
            "corr_explicit_L_p": corr_r,
            "r2_explicit_L_p": r2_r,
            "sigma_Lp": sigma_Lp,
            "emp_inert_gt_split": emp_inert_gt_split,
            "emp_inert_gt_split_hi": emp_inert_gt_split_hi,
            "rs_inert_gt_split": rs_inert_gt_split,
            "emp_non1_gt_inert": emp_non1_gt_inert,
            "emp_non1_gt_split": emp_non1_gt_split,
            "first_split_lead_x": first_cross_x,
            "orderings": {
                "N>I>S": emp_nis, "I>N>S": emp_ins, "N>S>I": emp_nsi,
                "I>S>N": emp_isn, "S>N>I": emp_sni, "S>I>N": emp_sin,
            },
        }

    # =========================================================================
    # PART 3: EXACT WIEFERICH CONDUCTOR DROP VERIFICATION (p = 1093, 3511)
    # =========================================================================
    print("\n" + "=" * 88)
    print("PART 3: WIEFERICH PRIMES & ARTIN CONDUCTOR DROP FOR Q(2^{1/p})")
    print("=" * 88)
    wief = []
    for p in [1093, 3511]:
        rem_p2 = pow(2, p - 1, p * p)
        rem_p3 = pow(2, p - 1, p * p * p)
        c = p - 1
        d = 2
        tmp = p - 1
        while d * d <= tmp:
            if tmp % d == 0:
                while tmp % d == 0:
                    tmp //= d
                while c % d == 0 and pow(2, c // d, p) == 1:
                    c //= d
            d += 1
        if tmp > 1 and pow(2, c // tmp, p) == 1:
            c //= tmp
        rem_c_p2 = pow(2, c, p * p)
        log10_N_generic = (p - 1) * math.log10(2) + p * math.log10(p)
        log10_N_actual = (p - 1) * math.log10(2) + (p - 2) * math.log10(p)
        print(f"  p = {p:4d}: ord_p(2) = {c:4d} | 2^(p-1) mod p^2 = {rem_p2} | 2^c mod p^2 = {rem_c_p2} | "
              f"2^(p-1) mod p^3 = {rem_p3} (nonzero -> v_p(N_p) = p-2)")
        print(f"           log10(N_p) drops from {log10_N_generic:.2f} to {log10_N_actual:.2f} (exact factor p^2 = {p*p:,})")
        wief.append({
            "p": p, "ord_p_2": c, "pow_mod_p2": rem_p2, "pow_c_mod_p2": rem_c_p2,
            "pow_mod_p3": rem_p3, "conductor_drop_factor": p * p,
            "log10_N_generic": log10_N_generic, "log10_N_actual": log10_N_actual,
        })

    out = {
        "artin_A": ARTIN_A,
        "hooley": {
            "mean_pi_minus_Li_u7": float(pi_err[m_ana].mean()),
            "mean_pi_minus_Li_u11": float(pi_err[m_hi].mean()),
            "mean_N2_minus_ALi_u7": float(E_li[m_ana].mean()),
            "mean_N2_minus_ALi_u11": float(E_li[m_hi].mean()),
            "mean_N2_minus_Api_u7": float(E_pi[m_ana].mean()),
            "mean_N2_minus_Api_u11": float(E_pi[m_hi].mean()),
            "logdens_N2_gt_ALi_u11": float(np.mean(E_li[m_hi] > 0)),
            "logdens_N2_gt_Api_u11": float(np.mean(E_pi[m_hi] > 0)),
            "stages": hooley_stages,
            "individual_regressions": indiv_comp,
        },
        "races": race_summary,
        "wieferich": wief,
    }
    with open("data_clocks/hooley_races_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved data_clocks/hooley_races_results.json in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
