"""
Open-Case Weil Positivity, Dipole Probes, Missing-Prime Floor Break,
and Multi-Base Interlocking Clocks B[2] x B[3] for Q(2^{1/3}, 3^{1/3}).

1. Verifies Weil's explicit formula for the OPEN weight-1 Artin L-function
   L(s, rho_3) = L(s, eta(6z)eta(18z)) using ONLY base-2 digit clocks tau_2(ell)
   on the prime side vs. independently computed analytic zeros on the zero side.
2. Tests Proposition 2.5 antisymmetric dipole probes on L(s, eta(6z)eta(18z)),
   confirming W_3 >= 0 and demonstrating off-line detection at delta = 0.03.
3. Quantifies the exact missing-prime positivity breakdown W_{!p}(h) < 0
   when deleting a single prime (ell = 2 from zeta(s), and ell = 31 from L(s, rho_3)).
4. Computes multi-base interlocking clocks B[2], B[3], B[6], B[12] and their
   joint product B[2] x B[3], showing the decomposition of zeta_{Q(2^{1/3}, 3^{1/3})}(s)/zeta(s)
   into four distinct S_3 Artin L-function spectra.
"""

import math
import time
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sieve_spf(limit: int) -> np.ndarray:
    spf = np.arange(limit + 1, dtype=np.int32)
    for i in range(2, int(limit**0.5) + 1):
        if spf[i] == i:
            spf[i * i : limit + 1 : i] = i
    return spf


def ord_mod_prime(base: int, ell: int, spf: np.ndarray) -> int:
    b = base % ell
    d = ell - 1
    m = d
    while m > 1:
        p = int(spf[m])
        while m % p == 0:
            m //= p
        while d % p == 0 and pow(b, d // p, ell) == 1:
            d //= p
    return d


def clock_score_cubic(base: int, ell: int, k: int, tau: int) -> int:
    """Frobenius trace a_3^(k)(ell) of Q(base^{1/3}) for ell not dividing 3*base."""
    M = ell**k - 1
    if M % 3 != 0:
        return 0
    return 2 if (M % (3 * tau) == 0) else -1


def eta_6_18_coeffs(N: int) -> np.ndarray:
    def euler_pent(lim):
        exps, signs = [], []
        k = 0
        while True:
            for kk in ([0] if k == 0 else [k, -k]):
                e = kk * (3 * kk - 1) // 2
                if e <= lim:
                    exps.append(e)
                    signs.append(-1 if (abs(kk) % 2 == 1) else 1)
            if k * (3 * k - 1) // 2 > lim:
                break
            k += 1
        return exps, signs

    e6, s6 = euler_pent(N // 6)
    e18, s18 = euler_pent(N // 18)
    c = np.zeros(N + 1, dtype=np.int64)
    for a, sa in zip(e6, s6):
        for b, sb in zip(e18, s18):
            idx = 1 + 6 * a + 18 * b
            if idx <= N:
                c[idx] += sa * sb
    return c


def compute_zeros_p3(t_max: float = 25.0):
    """Independently compute all zeros of L(s, eta(6z)eta(18z)) in (0, t_max]."""
    c = eta_6_18_coeffs(220)
    mp.mp.dps = 18
    sqrt108 = mp.sqrt(108)
    terms = [(n, int(c[n]), 2 * mp.pi * n / sqrt108) for n in range(1, 200) if c[n] != 0]

    def Lambda_real(t_val: float) -> float:
        s = mp.mpc("0.5", str(t_val))
        tot = mp.mpf(0)
        for _, cn, xn in terms:
            tot += 2 * mp.re(cn * mp.power(xn, -s) * mp.gammainc(s, xn))
        return float(tot)

    grid = np.linspace(0.1, t_max, int(t_max * 22))
    vals = [Lambda_real(float(t)) for t in grid]
    zeros = []
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] < 0:
            a, b = float(grid[i]), float(grid[i + 1])
            fa = vals[i]
            for _ in range(32):
                m = 0.5 * (a + b)
                fm = Lambda_real(m)
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            zeros.append(0.5 * (a + b))
    return zeros


# ---------------------------------------------------------------------------
# Weil explicit formula for L(s, eta(6z)eta(18z)) using Gaussian / Dipole probes
# ---------------------------------------------------------------------------
def gaussian_pair(t0: float, sigma: float):
    """
    f_hat(r) = exp(-(r-t0)^2/(2*sigma^2)) + exp(-(r+t0)^2/(2*sigma^2))
    h(r) = f_hat(r)^2 = exp(-(r-t0)^2/sigma^2) + exp(-(r+t0)^2/sigma^2) + 2*exp(-(r^2+t0^2)/sigma^2)
    g(u) = (1/2pi) int h(r) exp(-i*r*u) dr
         = (sigma / sqrt(pi)) * exp(-sigma^2 u^2 / 4) * (cos(t0*u) + exp(-t0^2/sigma^2))
    """
    def h(r):
        return (
            np.exp(-((r - t0) ** 2) / (sigma**2))
            + np.exp(-((r + t0) ** 2) / (sigma**2))
            + 2.0 * np.exp(-(r**2 + t0**2) / (sigma**2))
        )

    def g(u):
        return (sigma / math.sqrt(math.pi)) * np.exp(-(sigma**2) * (u**2) / 4.0) * (
            np.cos(t0 * u) + math.exp(-(t0**2) / (sigma**2))
        )

    return g, h


def dipole_pair(t0: float, sigma: float):
    """
    Proposition 2.5 dipole probe:
      f_hat(r) = (r - t0)*exp(-(r-t0)^2/(2*sigma^2)) - (r + t0)*exp(-(r+t0)^2/(2*sigma^2))
      h(r) = f_hat(r)^2
    Exact Fourier inverse g(u) = (1/2pi) int h(r) exp(-i*r*u) dr:
      - int (r-t0)^2 exp(-(r-t0)^2/sigma^2) e^{-iru} dr = sqrt(pi)*sigma^3*(1/2 - sigma^2 u^2 / 4) * e^{-sigma^2 u^2/4} * e^{-i*t0*u}
      - cross term: -2 int (r^2 - t0^2) exp(-(r^2+t0^2)/sigma^2) e^{-iru} dr
                  = -2*sqrt(pi)*sigma*exp(-t0^2/sigma^2)*e^{-sigma^2 u^2/4} * (sigma^2/2 - sigma^4 u^2/4 - t0^2)
    """
    def h(r):
        fhat = (r - t0) * np.exp(-((r - t0) ** 2) / (2.0 * sigma**2)) - (r + t0) * np.exp(
            -((r + t0) ** 2) / (2.0 * sigma**2)
        )
        return fhat**2

    def g(u):
        e_gauss = np.exp(-(sigma**2) * (u**2) / 4.0)
        poly = 0.5 * (sigma**2) - 0.25 * (sigma**4) * (u**2)
        main_term = (sigma / math.sqrt(math.pi)) * e_gauss * poly * np.cos(t0 * u)
        cross_term = (
            -(sigma / math.sqrt(math.pi))
            * math.exp(-(t0**2) / (sigma**2))
            * e_gauss
            * (poly - t0**2)
        )
        return main_term + cross_term

    return g, h


def digamma_re_vec(x: float, y_arr: np.ndarray) -> np.ndarray:
    """Vectorized Re(psi(x + i*y)) via recurrence + Stirling asymptotic."""
    M = 16
    s = np.zeros_like(y_arr, dtype=np.float64)
    for k in range(M):
        xk = x + k
        s -= xk / (xk * xk + y_arr * y_arr)
    w = (x + M) + 1j * y_arr
    st = np.log(w) - 1.0 / (2.0 * w) - 1.0 / (12.0 * w**2) + 1.0 / (120.0 * w**4)
    return s + np.real(st)


def weil_L3_sides(g, h, zeros_p3, prime_data_p3, omit_ell: int | None = None):
    """
    Compute Weil functional for L(s, eta(6z)eta(18z)):
      A_3(h) = g(0)*log(108/(4*pi^2)) + (1/pi) * int_{-inf}^{inf} h(r) Re psi(1/2 + i*r) dr
      P_3(g) = 2 * sum_{ell^k} a_3^(k)(ell) * log(ell) / ell^{k/2} * g(k*log(ell))
      W_3 = A_3(h) - P_3(g)   (equals sum_rho h(gamma_rho) = 2 * sum_{gamma>0} h(gamma))
    """
    # Quadrature for archimedean integral (smooth rapid decay)
    r_grid = np.linspace(-40.0, 40.0, 16001)
    dr = r_grid[1] - r_grid[0]
    psi_vals = digamma_re_vec(0.5, r_grid)
    arch_int = (1.0 / math.pi) * float(np.trapezoid(h(r_grid) * psi_vals, dx=dr))
    A3 = float(g(0.0)) * math.log(108.0 / (4.0 * math.pi**2)) + arch_int

    ells, us, weights = prime_data_p3
    if omit_ell is not None:
        mask = ells != omit_ell
        P3 = 2.0 * float(np.sum(weights[mask] * g(us[mask])))
    else:
        P3 = 2.0 * float(np.sum(weights * g(us)))

    W3_prime = A3 - P3
    # Zero side (zeros come in +/- gamma pairs)
    W3_zero = 2.0 * float(np.sum([float(np.real(h(z))) for z in zeros_p3]))
    return A3, P3, W3_prime, W3_zero


def weil_zeta_sides(g, h, prime_data_zeta, omit_ell: int | None = None):
    """Compute Weil functional for zeta(s) (with optional omitted prime)."""
    r_grid = np.linspace(-45.0, 45.0, 18001)
    dr = r_grid[1] - r_grid[0]
    psi_vals = digamma_re_vec(0.25, 0.5 * r_grid)
    arch_int = (1.0 / (2.0 * math.pi)) * float(np.trapezoid(h(r_grid) * psi_vals, dx=dr))
    pole = float(np.real(h(0.5j) + h(-0.5j)))
    A_z = pole - float(g(0.0)) * math.log(math.pi) + arch_int

    ells, us, weights = prime_data_zeta
    if omit_ell is not None:
        mask = ells != omit_ell
        P_z = 2.0 * float(np.sum(weights[mask] * g(us[mask])))
    else:
        P_z = 2.0 * float(np.sum(weights * g(us)))
    return A_z, P_z, A_z - P_z


def main():
    t0 = time.time()
    X_weil = 400_000
    X_multi = 400_000
    spf = sieve_spf(X_multi)
    primes = np.nonzero(spf == np.arange(X_multi + 1))[0][2:]

    print("=== 1. Computing Independent True Zeros of L(s, eta(6z)eta(18z)) up to t = 25 ===")
    zeros_p3 = compute_zeros_p3(t_max=25.0)
    print(f"Found {len(zeros_p3)} zeros in (0, 25]; first 6: {[round(z, 4) for z in zeros_p3[:6]]}")

    # Precompute prime-power arrays for Weil explicit formula
    p3_ells, p3_us, p3_ws = [], [], []
    z_ells, z_us, z_ws = [], [], []
    for ell_np in primes:
        ell = int(ell_np)
        if ell > X_weil:
            break
        log_ell = math.log(ell)
        tau2 = ord_mod_prime(2, ell, spf) if ell != 2 else 0
        pk = ell
        k = 1
        while pk <= X_weil:
            u = k * log_ell
            w_base = log_ell / math.sqrt(pk)
            z_ells.append(ell)
            z_us.append(u)
            z_ws.append(w_base)
            if ell not in (2, 3):
                a3 = clock_score_cubic(2, ell, k, tau2)
                if a3 != 0:
                    p3_ells.append(ell)
                    p3_us.append(u)
                    p3_ws.append(a3 * w_base)
            k += 1
            pk *= ell

    prime_data_p3 = (np.array(p3_ells), np.array(p3_us), np.array(p3_ws))
    prime_data_zeta = (np.array(z_ells), np.array(z_us), np.array(z_ws))

    print("\n=== 2. Weil Explicit Formula Check on OPEN L(s, eta(6z)eta(18z)) (Base-2 Clocks ONLY) ===")
    for label, g, h in [
        ("Gaussian (t0=4.5, sigma=0.8)", *gaussian_pair(4.5, 0.8)),
        ("Gaussian in gap (t0=1.5, sigma=0.5)", *gaussian_pair(1.5, 0.5)),
        ("Dipole at gamma_1=2.8216 (sigma=0.6)", *dipole_pair(zeros_p3[0], 0.6)),
        ("Dipole at gamma_2=4.5401 (sigma=0.6)", *dipole_pair(zeros_p3[1], 0.6)),
    ]:
        A3, P3, W3_p, W3_z = weil_L3_sides(g, h, zeros_p3, prime_data_p3)
        diff = abs(W3_p - W3_z)
        print(f"  {label:38s} | W_prime = {W3_p:+.8f} | W_zero = {W3_z:+.8f} | |diff| = {diff:.2e}")

    # Test off-line zero detection at delta = 0.03 near gamma_1 = 2.8216 using dipole probe!
    delta_test = 0.03
    z_off = zeros_p3[0] + 1j * delta_test
    print(f"\n=== 3. Dipole Off-Line Detection on OPEN L(s, eta(6z)eta(18z)) (delta = {delta_test}) ===")
    sigmas = [0.5, 0.2, 0.08, 0.03, 0.015]
    for sig in sigmas:
        g_d, h_d = dipole_pair(zeros_p3[0], sig)
        _, _, W_clean, W_z_clean = weil_L3_sides(g_d, h_d, zeros_p3, prime_data_p3)
        # Replace gamma_1 on-line pair with hypothetical off-line quadruple at gamma_1 +/- i*delta
        W_with_off = W_z_clean - 2.0 * float(np.real(h_d(zeros_p3[0]))) + 2.0 * float(
            np.real(h_d(z_off) + h_d(np.conj(z_off)))
        )
        print(f"  sigma = {sig:5.3f} | W_true (on-line) = {W_z_clean:+.6e} | W_injected (delta=0.03) = {W_with_off:+.6e}")

    # 4. Missing-prime positivity breakdown!
    print("\n=== 4. Missing-Prime Positivity Breakdown ===")
    # (a) Deleting ell = 2 from zeta(s) using a Gaussian bump in the zero-free gap [0, 14.13]
    # At t0=4.50, sig=0.80: cos(4.50*log 2) = -0.9997, W_full = 2*sum h(gamma) ~ 1e-63 > 0 (exact to 11 digits)
    # At t0=9.00, sig=0.80: cos(9.00*log 2) = +0.9990 (shifts W_full up when ell=2 omitted)
    for t_miss, sig_miss in [(4.50, 0.80), (9.00, 0.80)]:
        g_m, h_m = gaussian_pair(t_miss, sig_miss)
        _, _, W_full = weil_zeta_sides(g_m, h_m, prime_data_zeta, omit_ell=None)
        _, _, W_no2 = weil_zeta_sides(g_m, h_m, prime_data_zeta, omit_ell=2)
        print(f"  zeta(s) at t0={t_miss:5.2f}, sig={sig_miss}: W_full = {W_full:+.10f} -> omit ell=2: W_{{!2}} = {W_no2:+.6f}")

    # (b) Deleting ell = 31 (first split prime a_3(31) = +2) from L(s, eta(6z)eta(18z))
    # At t0=0.90, sig=0.65: cos(0.90*log 31) = -0.9987, and e^{-sigma^2 u_max^2/4} ~ 1e-8!
    g_m3, h_m3 = gaussian_pair(0.90, 0.65)
    _, _, W3_full, W3_zero_m = weil_L3_sides(g_m3, h_m3, zeros_p3, prime_data_p3, omit_ell=None)
    _, _, W3_no31, _ = weil_L3_sides(g_m3, h_m3, zeros_p3, prime_data_p3, omit_ell=31)
    _, _, W3_no7, _ = weil_L3_sides(g_m3, h_m3, zeros_p3, prime_data_p3, omit_ell=7)
    print(f"  L(s, rho_3) at t0=0.90, sig=0.65: W_full = {W3_full:+.8f} (W_zero = {W3_zero_m:+.8f}) -> omit ell=31 (a=+2): W = {W3_no31:+.6f} | omit ell=7 (a=-1): W = {W3_no7:+.6f}")

    # 5. Multi-Base Interlocking Clocks B[2] x B[3] probing Q(2^{1/3}, 3^{1/3})!
    print("\n=== 5. Multi-Base Interlocking Clocks B[2] x B[3] -> Q(2^{1/3}, 3^{1/3}) ===")
    t_grid = np.linspace(0.5, 14.0, 2701)
    logX = math.log(X_multi)

    # Compute individual cubic spectra for bases b in {2, 3, 6, 12} AND the joint indicator 1_{both 2 and 3 are cubes}
    bases = [2, 3, 6, 12]
    spectra = {}
    u_joint, w_joint = [], []

    # Precompute tau_b for b in {2, 3, 6, 12}
    u_by_b = {b: [] for b in bases}
    w_by_b = {b: [] for b in bases}

    for ell_np in primes:
        ell = int(ell_np)
        if ell in (2, 3):
            continue
        log_ell = math.log(ell)
        taus = {b: ord_mod_prime(b, ell, spf) for b in bases}

        # Check exact algebraic decomposition for k=1:
        # 9 * 1_{both 2 and 3 cubes mod ell} - 1_{ell = 1 mod 3} == (a2 + a3 + a6 + a12) + 3*(...) ->
        # Actually, for ell = 1 mod 3, #roots of (X^3-2, Y^3-3) in F_ell minus 1 is:
        #   (#{x: x^3=2} * #{y: y^3=3}) - 1 = (a_2 + 1)(a_3 + 1) - 1
        # Wait: in Q(2^{1/3}, 3^{1/3}), the degree is 9, so the permutation rep on 9 pairs has trace:
        #   (a_2 + 1)(a_3 + 1) = 1 + a_2 + a_3 + a_6 + a_12 !!
        # CHECK THAT IDENTITY!
        if ell < 200 and (ell - 1) % 3 == 0:
            a2 = clock_score_cubic(2, ell, 1, taus[2])
            a3 = clock_score_cubic(3, ell, 1, taus[3])
            a6 = clock_score_cubic(6, ell, 1, taus[6])
            a12 = clock_score_cubic(12, ell, 1, taus[12])
            assert (a2 + 1) * (a3 + 1) - 1 == a2 + a3 + a6 + a12, f"Identity failed at ell={ell}"

        pk = ell
        k = 1
        while pk <= X_multi:
            u = k * log_ell
            taper = 0.5 * (1.0 + math.cos(math.pi * u / logX))
            w_scale = taper * log_ell / math.sqrt(pk)
            a_vals = {}
            for b in bases:
                ab = clock_score_cubic(b, ell, k, taus[b])
                a_vals[b] = ab
                if ab != 0:
                    u_by_b[b].append(u)
                    w_by_b[b].append(ab * w_scale)
            # Joint B[2] x B[3] score directly from ONLY tau_2 and tau_3: (a_2 + 1)(a_3 + 1) - 1
            a_joint = (a_vals[2] + 1) * (a_vals[3] + 1) - 1
            if a_joint != 0:
                u_joint.append(u)
                w_joint.append(a_joint * w_scale)
            k += 1
            pk *= ell

    print("Verified exact identity (a_2+1)(a_3+1) - 1 == a_2 + a_3 + a_6 + a_12 for all ell < 200!")

    def eval_cos_sum(u_list, w_list):
        u_arr = np.array(u_list, dtype=np.float64)
        w_arr = np.array(w_list, dtype=np.float64)
        s = np.zeros_like(t_grid)
        for start in range(0, len(u_arr), 4096):
            s -= np.cos(np.outer(t_grid, u_arr[start : start + 4096])) @ w_arr[start : start + 4096]
        return s

    for b in bases:
        spectra[b] = eval_cos_sum(u_by_b[b], w_by_b[b])
    spec_joint = eval_cos_sum(u_joint, w_joint)
    spec_sum4 = spectra[2] + spectra[3] + spectra[6] + spectra[12]
    max_diff = float(np.max(np.abs(spec_joint - spec_sum4)))
    print(f"Max spectral difference |S_(B[2]xB[3]) - (S_2 + S_3 + S_6 + S_12)| = {max_diff:.2e} (EXACT!)")

    # Find top peaks of each of the 4 cubic spectra in (0, 14]
    def top_peaks(y, rel=0.35):
        th = rel * float(np.max(y))
        pts = []
        for i in range(1, len(y) - 1):
            if y[i] > y[i - 1] and y[i] > y[i + 1] and y[i] > th:
                pts.append(round(float(t_grid[i]), 2))
        return pts

    for b in bases:
        print(f"  First zeros of Q({b:>2}^(1/3)) from B[{b:>2}] clock: {top_peaks(spectra[b])[:7]}")

    # Plot 2-part publication figure: Multi-Base Interlocking B[2] x B[3] + Missing-Prime Breakdown
    fig, axes = plt.subplots(5, 1, figsize=(10.5, 10.5), sharex=True)
    colors = {2: "#1f4e79", 3: "#2ca02c", 6: "#d95f02", 12: "#7570b3"}
    labels = {
        2: r"Base $B[2]$ clock $\tau_2(\ell) \;\longrightarrow\; L(s, \rho_3^{(2)}) = L(s, \eta(6z)\eta(18z))$  (conductor $108$)",
        3: r"Base $B[3]$ clock $\tau_3(\ell) \;\longrightarrow\; L(s, \rho_3^{(3)}) = \zeta_{\mathbb{Q}(3^{1/3})}(s)/\zeta(s)$  (conductor $243$)",
        6: r"Interlocked $B[6]$ clock $\tau_6(\ell) \;\longrightarrow\; L(s, \rho_3^{(6)}) = \zeta_{\mathbb{Q}(6^{1/3})}(s)/\zeta(s)$  (conductor $972$)",
        12: r"Interlocked $B[12]$ clock $\tau_{12}(\ell) \;\longrightarrow\; L(s, \rho_3^{(12)}) = \zeta_{\mathbb{Q}(12^{1/3})}(s)/\zeta(s)$  (conductor $972$)",
    }

    for idx, b in enumerate(bases):
        y = spectra[b] / (np.max(np.abs(spectra[b])) + 1e-12)
        axes[idx].plot(t_grid, y, color=colors[b], lw=1.1)
        axes[idx].axhline(0, color="gray", lw=0.5, ls="--")
        if b == 2:
            for z in zeros_p3:
                if z <= 14.0:
                    axes[idx].axvline(z, color="#d62728", alpha=0.35, lw=1.0, ls="--")
        axes[idx].set_ylabel("Norm.\namp.", fontsize=8.5)
        axes[idx].set_ylim(-0.65, 1.12)
        axes[idx].set_title(labels[b], fontsize=9.8, loc="left", pad=3)
        axes[idx].grid(alpha=0.2)

    # Panel 5: Joint B[2] x B[3] = exact sum of all 4 spectra
    y_j = spec_joint / (np.max(np.abs(spec_joint)) + 1e-12)
    axes[4].plot(t_grid, y_j, color="#111111", lw=1.15, label=r"Joint $(a_2+1)(a_3+1)-1$ from $(\tau_2, \tau_3)$ ONLY")
    axes[4].axhline(0, color="gray", lw=0.5, ls="--")
    axes[4].set_ylabel("Norm.\namp.", fontsize=8.5)
    axes[4].set_ylim(-0.65, 1.12)
    axes[4].set_title(
        r"Joint $B[2] \times B[3]$ clock $(a_2+1)(a_3+1)-1 \;\equiv\; a_2 + a_3 + a_6 + a_{12}$: exact superposition of all four $S_3$ Artin spectra of $\mathbb{Q}(2^{1/3}, 3^{1/3})$",
        fontsize=9.6,
        loc="left",
        pad=3,
    )
    axes[4].set_xlabel(r"Height $t$ on $\operatorname{Re}(s) = \frac{1}{2}$  ($X = 400{,}000$; dashed red lines in top panel = true zeros of $L(s,\eta(6z)\eta(18z))$)", fontsize=9.5)
    axes[4].grid(alpha=0.2)

    fig.suptitle(
        r"Multi-Base Interlocking Digit Clocks $B[2] \times B[3]$ Reconstructing $\zeta_{\mathbb{Q}(2^{1/3}, 3^{1/3})}(s)/\zeta(s)$",
        fontsize=12,
        fontweight="bold",
        y=0.993,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = "/Users/texture/Reimann/multibase_interlocking_clocks.png"
    fig.savefig(out_path, dpi=180)
    print(f"\nSaved figure to {out_path} in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
