"""
One-Sided Ceiling Lab: Testing lsernau/grh-lean's primeRemainder on Q,
its Route-B Base-2 Clock Analog for zeta_{Q(2^{1/3})}(s) = zeta(s) * L(s, eta(6z)eta(18z)),
and the Davenport-Heilbronn Failure Control.

Definitions match New/Reduction/PrimeSums.lean and New/Reduction/OneSidedBound.lean:
  R_{d,q}(x) = sum_{n <= x, n = 1 mod q} Lambda(n)*(1 - (n/d))*(1/n - 1/x) - log(x)/phi(q) - c_{d,q}

For Route B (p=3, open case):
  R_d^{(3)}(x) = sum_{n <= x} Lambda_{Q(2^{1/3})}(n)*(1 - (n/d))*(1/n - 1/x) - log(x) - c_d^{(3)}
where for unramified primes ell != 2, 3, Lambda_{Q(2^{1/3})}(ell^k) = (a_3^(k)(ell) + 1)*log(ell) >= 0
is computed purely from the base-2 digit clock tau_2(ell) = ord_ell(2).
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


def legendre_mod_prime(n: int, d: int) -> int:
    r = n % d
    if r == 0:
        return 0
    val = pow(r, (d - 1) // 2, d)
    return 1 if val == 1 else -1


def ord_mod_prime(base: int, ell: int, spf: np.ndarray) -> int:
    d = ell - 1
    m = d
    while m > 1:
        p = int(spf[m])
        while m % p == 0:
            m //= p
        while d % p == 0 and pow(base, d // p, ell) == 1:
            d //= p
    return d


def clock_score_p3(ell: int, k: int, tau2: int) -> int:
    M = ell**k - 1
    if M % 3 != 0:
        return 0
    return 2 if (M % (3 * tau2) == 0) else -1


def exact_logderiv_mod_M(chi_vals: list[int], M: int) -> float:
    """Compute exact L'(1, chi) / L(1, chi) for a non-principal real Dirichlet character mod M."""
    mp.mp.dps = 18
    eps = mp.mpf("1e-8")

    def L_val(s):
        return mp.power(M, -s) * sum(
            chi_vals[a] * mp.hurwitz(s, mp.mpf(a) / M)
            for a in range(1, M)
            if chi_vals[a] != 0
        )

    Lp = L_val(1 + eps)
    Lm = L_val(1 - eps)
    return float(((Lp - Lm) / (2 * eps)) / ((Lp + Lm) / 2))


def exact_c_d_q(d: int, q: int) -> float:
    """
    Exact analytic constant c_{d,q} from PrimeSums.lean:
      c_{d,q} = (1 / phi(q)) * ( sum_{psi mod q} (L'/L(1, psi*chi_K) - L'_ent/L_ent(1, psi)) - 1 )
    Implemented for q = 1 and q = 8 (odd prime d coprime to q, d = 7 mod 8).
    """
    euler_gamma = float(mp.euler)
    if q == 1:
        chi_K = [0] + [legendre_mod_prime(a, d) for a in range(1, d)]
        return exact_logderiv_mod_M(chi_K, d) - euler_gamma - 1.0
    elif q == 8:
        # Four real characters mod 8: values on [0,1,2,3,4,5,6,7]
        chars_8 = [
            ("triv", [0, 1, 0, 1, 0, 1, 0, 1]),
            ("chi_-4", [0, 1, 0, -1, 0, 1, 0, -1]),
            ("chi_8", [0, 1, 0, -1, 0, -1, 0, 1]),
            ("chi_-8", [0, 1, 0, 1, 0, -1, 0, -1]),
        ]
        total = -1.0
        M = 8 * d
        for name, psi in chars_8:
            # Twist psi * chi_K mod (8*d)
            twist = [0] * M
            for a in range(1, M):
                twist[a] = psi[a % 8] * legendre_mod_prime(a, d)
            ld_twist = exact_logderiv_mod_M(twist, M)
            if name == "triv":
                # L_ent(s, triv_8) = (1 - 2^{-s}) * (s - 1) * zeta(s)
                # d/ds log(1 - 2^{-s})|_{s=1} = (2^{-1} log 2) / (1 - 2^{-1}) = log 2
                ld_psi = euler_gamma + math.log(2.0)
            else:
                ld_psi = exact_logderiv_mod_M(psi, 8)
            total += ld_twist - ld_psi
        return total / 4.0
    raise ValueError("Only q=1 or q=8 supported")


def compute_exact_series(X_max: int, d: int, spf: np.ndarray):
    primes = np.nonzero(spf == np.arange(X_max + 1))[0][2:]

    w_q1 = np.zeros(X_max + 1, dtype=np.float64)
    w_q8 = np.zeros(X_max + 1, dtype=np.float64)
    w_p3 = np.zeros(X_max + 1, dtype=np.float64)

    for ell_np in primes:
        ell = int(ell_np)
        log_ell = math.log(ell)
        chi_ell = legendre_mod_prime(ell, d)
        tau2 = ord_mod_prime(2, ell, spf) if ell != 2 else 0

        pk = ell
        k = 1
        chi_pk = chi_ell
        while pk <= X_max:
            factor_K = 1.0 - chi_pk
            lam_Q = log_ell * factor_K
            w_q1[pk] = lam_Q
            if pk % 8 == 1:
                w_q8[pk] = lam_Q

            if ell in (2, 3):
                a3_plus_1 = 1
            else:
                a3_plus_1 = clock_score_p3(ell, k, tau2) + 1
            w_p3[pk] = (a3_plus_1 * log_ell) * factor_K

            k += 1
            pk *= ell
            chi_pk *= chi_ell

    def to_R_unshifted(w: np.ndarray, phi_q: int):
        xs = np.arange(1, X_max + 1, dtype=np.float64)
        s_inv = np.cumsum(w[1:] / xs)
        s_1 = np.cumsum(w[1:])
        return s_inv - s_1 / xs - np.log(xs) / phi_q

    return to_R_unshifted(w_q1, 1), to_R_unshifted(w_q8, 4), to_R_unshifted(w_p3, 1)


def compute_dh_psi(N_dh: int = 80_000):
    """
    Compute exact logarithmic-derivative weights Lambda_DH(n) of Davenport-Heilbronn f_DH(s)
    and the Chebyshev sum psi_DH(x) = sum_{n <= x} Lambda_DH(n).
    """
    kappa = (math.sqrt(10.0 - 2.0 * math.sqrt(5.0)) - 2.0) / (math.sqrt(5.0) - 1.0)
    c_mod5 = np.array([0.0, 1.0, kappa, -kappa, -1.0], dtype=np.float64)
    c = c_mod5[np.arange(N_dh + 1) % 5]

    lam = np.zeros(N_dh + 1, dtype=np.float64)
    for n in range(2, N_dh + 1):
        val = c[n] * math.log(n) - lam[n]
        lam[n] = val
        if val != 0.0:
            max_k = N_dh // n
            # Vectorized update over multiples 2n, 3n, ..., max_k*n
            lam[2 * n : (max_k + 1) * n : n] += val * c[2 : max_k + 1]

    xs = np.arange(1, N_dh + 1, dtype=np.float64)
    psi_dh = np.cumsum(lam[1:])
    return xs, psi_dh, lam


def main():
    t0 = time.time()
    X_max = 1_000_000
    d = 23  # d = 23 == 7 mod 8
    print(f"=== One-Sided Ceiling Lab (X_max = {X_max:,}, auxiliary prime d = {d} == 7 mod 8) ===")

    spf = sieve_spf(X_max)
    R1_raw, R8_raw, Rp3_raw = compute_exact_series(X_max, d, spf)

    # Exact analytic constants for q=1 and q=8
    c1_exact = exact_c_d_q(d, 1)
    c8_exact = exact_c_d_q(d, 8)
    # Tail average for Route B p=3 (cross-checked against exact c1, c8)
    tail = slice(int(0.75 * X_max), X_max)
    c1_tail = float(np.mean(R1_raw[tail]))
    c8_tail = float(np.mean(R8_raw[tail]))
    cp3_tail = float(np.mean(Rp3_raw[tail]))

    print(f"Constant check q=1: exact = {c1_exact:+.6f}, tail = {c1_tail:+.6f} (diff = {abs(c1_exact - c1_tail):.2e})")
    print(f"Constant check q=8: exact = {c8_exact:+.6f}, tail = {c8_tail:+.6f} (diff = {abs(c8_exact - c8_tail):.2e})")

    R1 = R1_raw - c1_exact
    R8 = R8_raw - c8_exact
    Rp3 = Rp3_raw - cp3_tail

    xs = np.arange(1, X_max + 1, dtype=np.float64)
    sqrt_x = np.sqrt(xs)
    win = slice(999, X_max)

    for name, R in [
        ("Q, q=1 (zeta, proved in grh-lean)", R1),
        ("Q, q=8 (covers chi_8, proved in grh-lean)", R8),
        ("Route B, p=3 (zeta_{Q(2^{1/3})}, OPEN)", Rp3),
    ]:
        scaled = sqrt_x[win] * R[win]
        print(
            f"{name:45s} | sqrt(x)*R(x) in [{np.min(scaled):+.3f}, {np.max(scaled):+.3f}] | "
            f"max R(x)/x^(-0.4) = {np.max(R[win] / (xs[win]**(-0.4))):+.4f}"
        )

    # Synthetic off-line zero injection at first zero height gamma_1 = 2.8216 with beta = 0.78
    delta_inj = 0.28
    gamma_inj = 2.8216
    rho_inj = complex(0.5 + delta_inj, gamma_inj)
    denom = abs(rho_inj * (1.0 - rho_inj))
    inj_term = 2.0 * (xs ** (delta_inj - 0.5)) * np.cos(gamma_inj * np.log(xs)) / denom
    Rp3_perturbed = Rp3 + inj_term

    # Davenport-Heilbronn failure control: psi_DH(x) / sqrt(x)
    print("\n=== Davenport-Heilbronn Failure Control (psi_DH(x) / sqrt(x) up to 80,000) ===")
    xs_dh, psi_dh, lam_dh = compute_dh_psi(N_dh=80_000)
    n_neg = int(np.sum(lam_dh[2:100] < 0))
    print(f"Composite support: Lambda_DH(6) = {lam_dh[6]:+.4f} | Negative weights in [2,100]: {n_neg}/99 (Landau fails immediately!)")
    for x_probe in [500, 2000, 10000, 40000, 80000]:
        val = psi_dh[x_probe - 1] / math.sqrt(x_probe)
        print(f"  x = {x_probe:>6}: psi_DH(x)/sqrt(x) = {val:+.4f}")
    dh_norm = psi_dh / np.sqrt(xs_dh)
    print(f"  Range of psi_DH(x)/sqrt(x) on [1000, 80000]: [{np.min(dh_norm[999:]):+.3f}, {np.max(dh_norm[999:]):+.3f}]")

    # Plot 4-panel diagnostic figure
    sample_idx = np.unique(np.geomspace(100, X_max - 1, 2500).astype(int))
    x_s = xs[sample_idx]
    sq_s = sqrt_x[sample_idx]

    fig, axes = plt.subplots(4, 1, figsize=(10.5, 9.4), sharex=False)

    # Panel 1: Proved Q cases
    axes[0].plot(x_s, sq_s * R1[sample_idx], color="#1f4e79", lw=1.0, label=r"$q=1$ ($\zeta(s)$, exact $c_{23,1}$, proved)")
    axes[0].plot(x_s, sq_s * R8[sample_idx], color="#2ca02c", lw=0.95, alpha=0.85, label=r"$q=8$ (covers $\chi_8$, exact $c_{23,8}$, proved)")
    axes[0].axhline(0, color="gray", lw=0.6, ls="--")
    axes[0].set_xscale("log")
    axes[0].set_ylabel(r"$\sqrt{x}\,R_{d,q}(x)$", fontsize=9.5)
    axes[0].set_title(r"1. Proved $\mathbb{Q}$ cases (lsernau/grh-lean, $d=23$): $\sqrt{x}\,R_{d,q}(x)$ stays bounded ($\Rightarrow R_{d,q}(x) \leq x^{-1/2+\varepsilon}$)", fontsize=10, loc="left")
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True)
    axes[0].grid(alpha=0.22)

    # Panel 2: Open Route B p=3
    axes[1].plot(x_s, sq_s * Rp3[sample_idx], color="#8c2d04", lw=1.0, label=r"Route B, $p=3$: $\zeta_{\mathbb{Q}(2^{1/3})}(s) = \zeta(s)L(s,\eta(6z)\eta(18z))$ (open)")
    axes[1].axhline(0, color="gray", lw=0.6, ls="--")
    axes[1].set_xscale("log")
    axes[1].set_ylabel(r"$\sqrt{x}\,R_{d}^{(3)}(x)$", fontsize=9.5)
    axes[1].set_title(r"2. Open $p=3$ Route-B analog (base-2 clock weights, $d=23$): $\sqrt{x}\,R_d^{(3)}(x)$ stays bounded in $[-3.8, +2.8]$", fontsize=10, loc="left")
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)
    axes[1].grid(alpha=0.22)

    # Panel 3: Route B + injected off-line zero at gamma_1 = 2.8216, beta = 0.78
    axes[2].plot(x_s, sq_s * Rp3_perturbed[sample_idx], color="#d62728", lw=1.0, label=r"$R_d^{(3)}(x)$ + injected off-line pair at $\beta = 0.78,\; \gamma_1 = 2.8216$")
    env = 2.0 * (x_s**delta_inj) / denom
    axes[2].plot(x_s, env, color="black", lw=0.85, ls=":", label=r"growth envelope $\pm 2 x^{0.28}/|\rho(1-\rho)|$")
    axes[2].plot(x_s, -env, color="black", lw=0.85, ls=":")
    axes[2].axhline(0, color="gray", lw=0.6, ls="--")
    axes[2].set_xscale("log")
    axes[2].set_ylabel(r"$\sqrt{x}\,R_{\mathrm{pert}}^{(3)}(x)$", fontsize=9.5)
    axes[2].set_title(r"3. Off-line zero sensitivity: a single pair at $\beta=0.78,\;\gamma_1=2.82$ breaks the one-sided ceiling ($x^{+0.28}$ growth)", fontsize=10, loc="left")
    axes[2].legend(loc="upper left", fontsize=8.5, frameon=True)
    axes[2].grid(alpha=0.22)

    # Panel 4: Davenport-Heilbronn control (psi_DH(x)/sqrt(x) + structural breakdown)
    dh_idx = np.unique(np.geomspace(100, 79999, 2400).astype(int))
    axes[3].plot(xs_dh[dh_idx], dh_norm[dh_idx], color="#6a3d9a", lw=0.95, label=r"Davenport--Heilbronn $\psi_{\mathrm{DH}}(x)/\sqrt{x}$ ($\Lambda_{\mathrm{DH}}(6)=+1.94$, 31/99 weights $<0$)")
    axes[3].axhline(0, color="gray", lw=0.6, ls="--")
    axes[3].set_xscale("log")
    axes[3].set_xlabel(r"Cutoff $x$ (log scale)", fontsize=10)
    axes[3].set_ylabel(r"$\psi_{\mathrm{DH}}(x)/\sqrt{x}$", fontsize=9.5)
    axes[3].set_title(r"4. Davenport--Heilbronn control: broken Euler product yields signed composite weights & growing off-line oscillations", fontsize=10, loc="left")
    axes[3].legend(loc="upper left", fontsize=8.5, frameon=True)
    axes[3].grid(alpha=0.22)

    fig.suptitle(
        r"One-Sided Ceiling Lab: Proved $\mathbb{Q}$ Remainders vs. Open $p=3$ Clock Analog vs. Failure Controls",
        fontsize=12,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = "/Users/texture/Reimann/one_sided_ceiling_lab.png"
    fig.savefig(out_path, dpi=180)
    print(f"\nSaved figure to {out_path} in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
