"""
Independent verification of Base-2 Digit-Clock Zero Recovery for L(s, rho_3) = L(s, eta(6z)eta(18z)).

This script directly tests all three points of skeptical review:
  1. Algebraic exactness: verifies that the base-2 digit-clock rule using ONLY tau_2(ell) = ord_ell(2)
     reproduces the exact Fourier coefficients c_ell of the classical weight-1 modular form
     f(z) = eta(6z)*eta(18z) in S_1(Gamma_0(108), chi_{-3}) for EVERY prime 5 <= ell <= 100,000.
  2. Independent true zeros: computes the true zeros of L(s, f) on Re(s) = 1/2 for 0 < t <= 16
     directly from the analytic completed L-function Lambda(s, f) via incomplete Gamma series
     (verified against the functional equation to machine precision).
  3. Multi-truncation stabilization: computes the clock-only Fourier spectrum at
     X = 10^3, 10^4, 10^5, 10^6 (using ONLY tau_2(ell)) and measures peak convergence against
     the true zeros, generating a publication-ready diagnostic figure.
"""

import math
import time
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. Exact q-expansion of f(z) = eta(6z) * eta(18z) = q * prod (1-q^{6n})(1-q^{18n})
# ---------------------------------------------------------------------------
def eta_6_18_coeffs(N: int) -> np.ndarray:
    """Return array c[0..N] where f(z) = eta(6z)eta(18z) = sum_{n>=1} c[n] q^n."""
    # Euler pentagonal theorem: prod_{n>=1} (1 - x^n) = sum_{k in Z} (-1)^k x^{k(3k-1)/2}
    def euler_pentagonal(limit_m: int):
        exps = []
        signs = []
        k = 0
        while True:
            for kk in ([0] if k == 0 else [k, -k]):
                e = kk * (3 * kk - 1) // 2
                if e <= limit_m:
                    exps.append(e)
                    signs.append(-1 if (abs(kk) % 2 == 1) else 1)
            if k * (3 * k - 1) // 2 > limit_m:
                break
            k += 1
        return exps, signs

    e6, s6 = euler_pentagonal(N // 6)
    e18, s18 = euler_pentagonal(N // 18)

    c = np.zeros(N + 1, dtype=np.int64)
    for a, sa in zip(e6, s6):
        ea = 6 * a
        for b, sb in zip(e18, s18):
            idx = 1 + ea + 18 * b
            if idx <= N:
                c[idx] += sa * sb
    return c


# ---------------------------------------------------------------------------
# 2. Sieve + smallest prime factor + multiplicative order tau_2(ell) = ord_ell(2)
# ---------------------------------------------------------------------------
def sieve_spf(limit: int):
    spf = np.arange(limit + 1, dtype=np.int32)
    for i in range(2, int(limit**0.5) + 1):
        if spf[i] == i:
            spf[i * i : limit + 1 : i] = i
    return spf


def prime_factors_of(n: int, spf: np.ndarray):
    factors = []
    while n > 1:
        p = int(spf[n])
        factors.append(p)
        while n % p == 0:
            n //= p
    return factors


def ord_mod_prime(base: int, ell: int, spf: np.ndarray) -> int:
    """Exact multiplicative order of `base` mod prime `ell`."""
    d = ell - 1
    for p in prime_factors_of(ell - 1, spf):
        while d % p == 0 and pow(base, d // p, ell) == 1:
            d //= p
    return d


def clock_score_p3(ell: int, k: int, tau2: int) -> int:
    """Proposition 5.2 clock rule for p=3 using ONLY ell, k, tau_2(ell)."""
    M = ell**k - 1
    if M % 3 != 0:
        return 0
    return 2 if (M % (3 * tau2) == 0) else -1


# ---------------------------------------------------------------------------
# 3. Independent analytic zeros of L(s, eta(6z)eta(18z)) via completed Lambda(s, f)
# ---------------------------------------------------------------------------
def compute_true_zeros_p3(c: np.ndarray, t_max: float = 16.0):
    """
    For f(z) = eta(6z)eta(18z) in S_1(Gamma_0(108), chi_{-3}):
      Lambda(s, f) = (sqrt(108)/(2*pi))^s * Gamma(s) * L(s, f) = Lambda(1-s, f).
    Using Mellin transform split at y = 1:
      Lambda(s, f) = sum_{n>=1} c_n * [ x_n^{-s} Gamma(s, x_n) + x_n^{-(1-s)} Gamma(1-s, x_n) ]
    where x_n = 2*pi*n / sqrt(108).
    On s = 1/2 + i*t, the two terms are complex conjugates, so Lambda(1/2 + i*t, f) is real.
    """
    mp.mp.dps = 18
    # First verify modularity f(i / (y*sqrt(108))) == y * f(i*y / sqrt(108))
    sqrt108 = mp.sqrt(108)
    y_test = mp.mpf("1.37")

    def f_at_iy(y_val):
        q = mp.exp(-2 * mp.pi * y_val / sqrt108)
        total = mp.mpf(0)
        for n in range(1, 200):
            if c[n] != 0:
                total += int(c[n]) * (q**n)
        return total

    lhs = f_at_iy(1 / y_test)
    rhs = y_test * f_at_iy(y_test)
    mod_err = abs(lhs - rhs)
    print(f"[Sanity] Modularity check f(i/(y*sqrt(108))) = y*f(iy/sqrt(108)): error = {float(mod_err):.2e}")

    # Collect nonzero (n, c_n) up to n=160 (since 2*pi*160/sqrt(108) ~ 96.7, e^{-96.7} < 10^{-42})
    terms = [(n, int(c[n]), 2 * mp.pi * n / sqrt108) for n in range(1, 160) if c[n] != 0]

    def Lambda_real(t_val: float) -> float:
        s = mp.mpc("0.5", str(t_val))
        total = mp.mpf(0)
        for _, cn, xn in terms:
            # Re( xn^{-s} * Gamma(s, xn) )
            val = cn * mp.power(xn, -s) * mp.gammainc(s, xn)
            total += 2 * mp.re(val)
        return float(total)

    # Scan t on a fine grid to bracket sign changes, then bisect
    grid = np.linspace(0.1, t_max, 320)
    vals = [Lambda_real(float(t)) for t in grid]
    zeros = []
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] < 0:
            a, b = float(grid[i]), float(grid[i + 1])
            fa = vals[i]
            for _ in range(30):
                m = 0.5 * (a + b)
                fm = Lambda_real(m)
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            zeros.append(0.5 * (a + b))
    return zeros


# ---------------------------------------------------------------------------
# 4. Clock-only Fourier spectrum at multiple truncations X
# ---------------------------------------------------------------------------
def compute_clock_spectrum(t_grid: np.ndarray, X: int, primes: np.ndarray, tau2_map: dict):
    """
    Compute tapered clock-only spectrum using ONLY tau_2(ell):
      S(t; X) = -Re sum_{ell^k <= X, ell not in {2,3}} w(k*log(ell)/log(X)) * a_3^(k)(ell) * log(ell) / ell^{k/2} * exp(-i*t*k*log(ell))
    Hann taper w(u) = 0.5*(1 + cos(pi*u)) suppresses Gibbs sidelobes.
    """
    logX = math.log(X)
    u_list = []
    w_list = []
    for ell_np in primes:
        ell = int(ell_np)
        if ell > X:
            break
        if ell in (2, 3):
            continue
        tau2 = tau2_map[ell]
        log_ell = math.log(ell)
        pk = ell
        k = 1
        while pk <= X:
            a = clock_score_p3(ell, k, tau2)
            if a != 0:
                u = k * log_ell
                taper = 0.5 * (1.0 + math.cos(math.pi * u / logX))
                weight = taper * a * log_ell / math.sqrt(pk)
                u_list.append(u)
                w_list.append(weight)
            k += 1
            pk *= ell

    u_arr = np.array(u_list, dtype=np.float64)
    w_arr = np.array(w_list, dtype=np.float64)
    # Vectorized cosine transform in chunks to keep memory tiny
    spec = np.zeros_like(t_grid)
    chunk = 4096
    for start in range(0, len(u_arr), chunk):
        uc = u_arr[start : start + chunk]
        wc = w_arr[start : start + chunk]
        spec -= np.cos(np.outer(t_grid, uc)) @ wc
    return spec, len(u_arr)


def find_local_peaks(t_grid: np.ndarray, y: np.ndarray, rel_threshold: float = 0.25):
    """Find prominent local maxima above rel_threshold * max(y)."""
    thresh = float(rel_threshold * np.max(y))
    peaks = []
    for i in range(1, len(y) - 1):
        if y[i] > y[i - 1] and y[i] > y[i + 1] and y[i] > thresh:
            # Parabolic interpolation for sub-grid peak accuracy
            denom = y[i - 1] - 2 * y[i] + y[i + 1]
            delta = 0.5 * (y[i - 1] - y[i + 1]) / denom if denom != 0 else 0.0
            dt = t_grid[1] - t_grid[0]
            peaks.append((float(t_grid[i] + delta * dt), float(y[i])))
    return peaks


def main():
    t0 = time.time()
    X_max = 1_000_000
    N_check = 100_000

    print("=== PART A: Exact Algebraic Verification (p=3 clock rule vs eta(6z)eta(18z)) ===")
    c_eta = eta_6_18_coeffs(N_check)
    spf = sieve_spf(X_max)
    primes = np.nonzero(spf == np.arange(X_max + 1))[0][2:]  # all primes >= 2

    tau2_map = {}
    for ell_np in primes:
        ell = int(ell_np)
        if ell != 2:
            tau2_map[ell] = ord_mod_prime(2, ell, spf)

    checked = 0
    mismatches = 0
    for ell_np in primes:
        ell = int(ell_np)
        if ell > N_check:
            break
        if ell in (2, 3):
            continue
        a_clock = clock_score_p3(ell, 1, tau2_map[ell])
        if a_clock != int(c_eta[ell]):
            mismatches += 1
        checked += 1

    print(f"Checked all {checked} unramified primes 5 <= ell <= {N_check:,}: mismatches = {mismatches}")
    assert mismatches == 0, "Mismatch found!"

    print("\n=== PART B: Independent True Zeros of L(s, eta(6z)eta(18z)) up to t = 16 ===")
    true_zeros = compute_true_zeros_p3(c_eta, t_max=16.0)
    print(f"Found {len(true_zeros)} true zeros in (0, 16]:")
    print("  " + ", ".join(f"{z:.4f}" for z in true_zeros))

    print("\n=== PART C: Multi-Truncation Base-2 Clock Spectrum Stabilization ===")
    t_grid = np.linspace(0.5, 16.0, 3101)  # dt = 0.005
    truncations = [1_000, 10_000, 100_000, 1_000_000]
    results = {}

    for X in truncations:
        spec, n_terms = compute_clock_spectrum(t_grid, X, primes, tau2_map)
        peaks = find_local_peaks(t_grid, spec, rel_threshold=0.25)
        peak_ts = [p[0] for p in peaks]

        # Match against true zeros
        matched_errs = []
        for z in true_zeros:
            if peak_ts:
                best = min(abs(pt - z) for pt in peak_ts)
                if best <= 0.15:
                    matched_errs.append(best)
        false_peaks = sum(
            1 for pt in peak_ts if all(abs(pt - z) > 0.20 for z in true_zeros)
        )
        med_err = float(np.median(matched_errs)) if matched_errs else float("nan")
        results[X] = (spec, n_terms, peaks, len(matched_errs), false_peaks, med_err)
        print(
            f"X = {X:>9,} | nonzero clock terms = {n_terms:>6,} | "
            f"peaks = {len(peaks):>2} | matched (<=0.15) = {len(matched_errs):>2}/{len(true_zeros)} | "
            f"false peaks = {false_peaks:>2} | median err = {med_err:.4f}"
        )

    # Detailed side-by-side table at X = 1,000,000
    spec_1m, _, peaks_1m, _, _, _ = results[1_000_000]
    peak_ts_1m = [p[0] for p in peaks_1m]
    print("\nSide-by-side comparison at X = 1,000,000 (Base-2 clocks ONLY vs. True L(s, eta(6z)eta(18z)) zeros):")
    print(f"{'#':>3} | {'True zero':>10} | {'Clock peak':>10} | {'|Error|':>9}")
    print("-" * 42)
    for idx, z in enumerate(true_zeros, 1):
        nearest = min(peak_ts_1m, key=lambda pt: abs(pt - z))
        err = abs(nearest - z)
        print(f"{idx:>3} | {z:>10.4f} | {nearest:>10.4f} | {err:>9.4f}")

    # Plot 4-panel stabilization figure
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 8.8), sharex=True)
    for ax, X in zip(axes, truncations):
        spec, n_terms, peaks, n_match, n_false, med_err = results[X]
        spec_norm = spec / (np.max(np.abs(spec)) + 1e-12)
        for z in true_zeros:
            ax.axvline(z, color="#d62728", alpha=0.35, lw=1.1, ls="--")
        ax.plot(t_grid, spec_norm, color="#1f4e79", lw=1.15)
        ax.axhline(0, color="gray", lw=0.5, alpha=0.5)
        ax.set_ylabel("Norm.\namp.", fontsize=9)
        ax.set_ylim(-0.65, 1.12)
        title_str = (
            f"X = {X:,}  ({n_terms:,} nonzero clock terms)  —  "
            f"matched {n_match}/{len(true_zeros)}, false peaks: {n_false}"
            + (f", median err: {med_err:.4f}" if not math.isnan(med_err) else "")
        )
        ax.set_title(title_str, fontsize=10, loc="left", pad=4)
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel(
        r"Height $t$ on $\operatorname{Re}(s) = \frac{1}{2}$   "
        r"(dashed red lines = independently computed true zeros of $L(s, \eta(6z)\eta(18z))$)",
        fontsize=10,
    )
    fig.suptitle(
        r"Base-2 Digit-Clock Zero Recovery & Truncation Stabilization for $L(s, \rho_3) = L(s, \eta(6z)\eta(18z))$",
        fontsize=12,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = "/Users/texture/Reimann/clock_recovery_verification.png"
    fig.savefig(out_path, dpi=180)
    print(f"\nSaved figure to {out_path} in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
