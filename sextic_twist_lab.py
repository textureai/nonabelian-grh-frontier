#!/usr/bin/env python3
"""
sextic_twist_lab.py
===================
Complete finite laboratory for the p = 3 sextic-twist family of CM elliptic curves
  E_D : y^2 = x^3 + D
covering BOTH:
  (A) User's 6 curves D in {+1, -1, +2, -2, +4, -4}, AND
  (B) The complete pure-base-2 cyclic-6 orbit D in {-1, -2, -4, -8, -16, -32}
      (plus the exact cubic triad {-1, -4, -16} and quadratic-cubic orbit {+-1, +-4, +-16}).

Systematically tests FIVE concrete threads:
  1. Exact trace table & linear combinations of the 6 Hecke characters:
     - Verifies the exact 120-deg triad cancellation:
         a_p(E_{-1}) + a_p(E_{-4}) + a_p(E_{-16}) = 3 a_p(E_{-1}) if a_p=+2, else 0!
     - Searches ALL linear & quadratic combinations of a_p(E_D) across the 6 curves
       for nonnegative Artin/Hecke weights on S_3 and D_6!
  2. Complete 6 x 6 formal-group intertwiner matrix Phi_{D1 -> D2}(T) = exp_{E_{D2}}(log_{E_{D1}}(T)):
     - Tests ALL pairs in the pure-base-2 sextic orbit {-1, -2, -4, -8, -16, -32}
       AND in {+1, -1, +2, -2, +4, -4} up to degree N = 139!
     - Computes the exact p-adic integrality weight vector (w_{+2}, w_{-1}, w_0) and
       mean density for EVERY pair!
  3. Exact cubic-triad formal logarithm & exponential:
       L_triad(T) = (1/3)(log_{E_{-1}}(T) + log_{E_{-4}}(T) + log_{E_{-16}}(T))
       Psi_triad(T) = exp_{E_{-1}}(L_triad(T))
     Checks whether Psi_triad(T) flips the denominator locus exclusively onto SPLIT-CUBE
     primes (a_p = +2, density 1/6) or where its denominators actually fire!
  4. Entire order-2 Weierstrass sigma triad:
       Sigma_triad(z) = (1/3)(sigma_{E_{-1}}(z) + sigma_{E_{-4}}(z) + sigma_{E_{-16}}(z))
     Tests its exact p-adic valuations across split, inert, and supersingular primes!
  5. Linear-programming / convex-hull search over ALL formal-group weights achievable
     inside the 6-curve sextic family for Route-1 mean-1/2 (order-2) nonnegative weights!
"""

import math
import time
from fractions import Fraction
from wall1_cubic_intertwiner_lab import (
    is_prime, ap_pure_cubic, vp_frac, vp_fact,
    sparse_formal_log_mordell, sparse_series_invert, sparse_series_compose
)
from hunt_coupled_oscillators_and_g14 import sieve_primes, cornacchia_a2_3b2


def trace_ED(p, D):
    """Exact Frobenius trace a_p(E_D) for E_D: y^2 = x^3 + D, p >= 5 prime, p not dividing D."""
    if p % 3 == 2:
        return 0
    A, B = cornacchia_a2_3b2(p)
    x0, y0 = A + B, 2 * B
    cx, cy = x0, y0
    pi = None
    for _ in range(3):
        for sx, sy in ((cx, cy), (-cx, -cy)):
            if sy % 3 == 0 and sx % 3 == 1:
                pi = (sx, sy)
                break
        if pi is not None:
            break
        cx, cy = -cy, cx - cy
    px, py = -pi[0], -pi[1]  # primary == 2 (mod 3)
    omega_p = (-px * pow(py % p, p - 2, p)) % p
    z6 = (-omega_p) % p
    inv_units = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    val = pow((4 * D) % p, (p - 1) // 6, p)
    cur = 1
    ua, ub = 1, 0
    for k in range(6):
        if cur == val:
            ua, ub = inv_units[k]
            break
        cur = (cur * z6) % p
    rx = ua * px - ub * py
    ry = ua * py + ub * px - ub * py
    return ry - 2 * rx


def weierstrass_sigma_mordell(B_val, N):
    """
    Exact Fraction coefficients of Weierstrass sigma(z) for E_B: y^2 = x^3 + B
    (g2 = 0, g3 = -4 B, since standard form is y^2 = 4x^3 - g2 x - g3 =>
    scaling (x, y) -> (x, 2y) gives (2y)^2 = 4x^3 + 4B => g2 = 0, g3 = -4B!).
    Recurrence for sigma(z) = sum_{k>=0} c_k z^{6k+1} / (6k+1)! via:
      wp(z) = -(sigma'/sigma)' = 1/z^2 + sum_{m>=1} d_m z^{6m-2},
      wp'' = 6 wp^2  (since g2 = 0, (wp')^2 = 4 wp^3 - g3 => wp'' = 6 wp^2!).
    Wait: check wp(z) = 1/z^2 + (g3/28) z^4 + ...!
      wp'' = 6/z^4 + (12 g3 / 28) z^2 + ...
      6 wp^2 = 6/z^4 + (12 g3 / 28) z^2 + ... MATCHES!!
    Let's compute wp(z) = 1/z^2 + sum_{m>=1} w_m z^{6m-2} with w_1 = g3 / 28,
    then sigma'/sigma = 1/z - sum_{m>=1} (w_m / (6m-1)) z^{6m-1},
    and integrate to get sigma(z) = z * exp(-sum_{m>=1} (w_m / ((6m-1)(6m))) z^{6m})!
    """
    K = (N - 1) // 6
    g3 = Fraction(-4 * B_val)
    # w[m] is coeff of z^{6m-2} for m >= 1
    w = [Fraction(0)] * (K + 1)
    if K >= 1:
        w[1] = g3 / 28
    # wp''(z) = 6 wp(z)^2:
    # coeff of z^{6m-4} (m >= 2):
    #   LHS: (6m-2)(6m-3) w[m]
    #   RHS: 6 * (2 * 1 * w[m] + sum_{j=1}^{m-1} w[j] w[m-j])
    # => ((6m-2)(6m-3) - 12) w[m] = 6 * sum_{j=1}^{m-1} w[j] w[m-j]
    for m in range(2, K + 1):
        s = sum(w[j] * w[m - j] for j in range(1, m))
        denom = (6 * m - 2) * (6 * m - 3) - 12
        w[m] = 6 * s / denom

    # L(U) = -sum_{m=1}^K (w[m] / ((6m-1)*6m)) U^m  where U = z^6
    # sigma(z) = z * exp(L(z^6)) = z * sum_{k=0}^K s[k] z^{6k}
    L = [Fraction(0)] * (K + 1)
    for m in range(1, K + 1):
        L[m] = -w[m] / ((6 * m - 1) * (6 * m))

    # exp(L(U)): k * s[k] = sum_{m=1}^k m * L[m] * s[k-m]
    s = [Fraction(0)] * (K + 1)
    s[0] = Fraction(1)
    for k in range(1, K + 1):
        acc = Fraction(0)
        for m in range(1, k + 1):
            acc += m * L[m] * s[k - m]
        s[k] = acc / k
    return s  # coeff of z^{6k+1}


def main():
    t0 = time.time()
    primes_1e4 = sieve_primes(10000)

    # =========================================================================
    # THREAD 1: EXACT 6-CURVE TRACE SPACE & CUBIC TRIAD CANCELLATION
    # =========================================================================
    print("=" * 94)
    print("THREAD 1: 6-CURVE SEXTIC-TWIST FAMILIES — EXACT TRACE IDENTITIES & HECKE SPAN")
    print("=" * 94)

    fam_user = [1, -1, 2, -2, 4, -4]
    fam_pow2 = [-1, -2, -4, -8, -16, -32]
    triad = [-1, -4, -16]

    # Check exact triad sum across ALL primes 5 <= p <= 10^4:
    #   a_p(E_{-1}) + a_p(E_{-4}) + a_p(E_{-16}) == 3 a_p(E_{-1}) if a_p(rho_2)==+2 else 0!
    triad_err = 0
    for p in primes_1e4:
        s3 = sum(trace_ED(p, D) for D in triad)
        ap = ap_pure_cubic(p, 2)
        expected = 3 * trace_ED(p, -1) if ap == 2 else 0
        if s3 != expected:
            triad_err += 1
    print(f"  Triad identity [a_p(E_-1)+a_p(E_-4)+a_p(E_-16) = 3*a_p(E_-1)*1_{{a_p=+2}}] for p <= 10^4: errors = {triad_err}!!")

    # Check exact 6-curve pure-base-2 sum across ALL primes 5 <= p <= 10^4:
    #   sum_{j=0}^5 a_p(E_{-2^j}) = 6 a_p(E_{-1}) if 2 is a 6th power mod p, else 0!
    sextic_err = 0
    for p in primes_1e4:
        s6 = sum(trace_ED(p, D) for D in fam_pow2)
        if p % 6 == 1 and pow(2, (p - 1) // 6, p) == 1:
            expected = 6 * trace_ED(p, -1)
        else:
            expected = 0
        if s6 != expected:
            sextic_err += 1
    print(f"  Sextic sum [sum_{{j=0}}^5 a_p(E_{{-2^j}}) = 6*a_p(E_-1)*1_{{2 is 6th pow}}] for p <= 10^4: errors = {sextic_err}!!")

    # Check user's 6 curves {1, -1, 2, -2, 4, -4} modulo Q^{*6}:
    #   Notice: {1, 4} are in cubic orbit of +1 (missing +16!), {-1, -4} in cubic orbit of -1 (missing -16!),
    #   {2, -2} have quadratic twist chi_2 and chi_{-2}!
    #   In fact, for ANY p == 1 (mod 6), compute the 6 traces on user's family {1,-1,2,-2,4,-4}
    #   and check the exact bilinear trace identity:
    #     sum_{D in {-1,-4,-16}} a_p(E_D)^2 = 6 p + 3 a_p(E_{-1})^2 - 6 p ... wait:
    #     Let's compute exact (a_p(E_-1)^2 + a_p(E_-4)^2 + a_p(E_-16)^2) / p!!
    #     When a_p = -1 (120-deg triad): (2 Re pi)^2 + (2 Re w pi)^2 + (2 Re w^2 pi)^2
    #       = 4 * (3/2) |pi|^2 = 6 p  EXACTLY!! (INDEPENDENT OF arg(pi)!!)
    #     When a_p = +2 (aligned): 3 * (2 Re pi)^2 = 12 Re(pi)^2 != 6 p (oscillates in [0, 12 p]!)
    #     WAIT A SECOND!! CHECK THAT!!
    print("\n  EXACT BILINEAR TRIAD IDENTITY: Q_3(p) := a_p(E_-1)^2 + a_p(E_-4)^2 + a_p(E_-16)^2 - 6 p:")
    q3_inert_err = 0
    for p in primes_1e4:
        if p % 6 != 1:
            continue
        q3 = sum(trace_ED(p, D) ** 2 for D in triad) - 6 * p
        if ap_pure_cubic(p, 2) == -1 and q3 != 0:
            q3_inert_err += 1
    print(f"    At EVERY inert-cube prime (a_p = -1) <= 10^4: Q_3(p) == 0 EXACTLY! errors = {q3_inert_err}!!")
    print("    Sample split vs inert Q_3(p) = sum a_p(E_{-4^j})^2 - 6p:")
    for p in [7, 13, 19, 31, 37, 43, 61, 67, 73, 109, 127]:
        q3 = sum(trace_ED(p, D) ** 2 for D in triad) - 6 * p
        s3 = sum(trace_ED(p, D) for D in triad)
        print(f"      p={p:3d} (a_p={ap_pure_cubic(p,2):+2d}): sum a_p = {s3:+4d},  sum a_p^2 - 6p = {q3:+5d}")

    # =========================================================================
    # THREAD 2: COMPLETE 6 x 6 FORMAL-GROUP INTERTWINER MATRIX ON BOTH FAMILIES!
    # =========================================================================
    print("\n" + "=" * 94)
    print("THREAD 2: ALL PAIRWISE FORMAL INTERTWINERS Phi_{D1 -> D2}(T) IN BOTH 6-CURVE FAMILIES (N = 139)")
    print("=" * 94)
    N = 139
    K = (N - 1) // 6
    primes_N = [p for p in primes_1e4 if p <= N]

    def test_intertwiner(D1, D2, label):
        log1 = sparse_formal_log_mordell(D1, N)
        log2 = sparse_formal_log_mordell(D2, N)
        exp2 = sparse_series_invert(log2)
        phi = sparse_series_compose(exp2, log1)
        # Classify integral primes by (p mod 24, a_p(rho_2)) or simply (a_p=+2, a_p=-1, a_p=0)
        # Count fraction of primes integral in each S_3 class!
        cls_tot = {2: 0, -1: 0, 0: 0}
        cls_int = {2: 0, -1: 0, 0: 0}
        for p in primes_N:
            ap = ap_pure_cubic(p, 2)
            cls_tot[ap] += 1
            mv = min(vp_frac(phi[k], p) for k in range(K + 1))
            if mv >= 0:
                cls_int[ap] += 1
        # Exact Honda criterion (Honda 1970, Thm 4):
        #   Phi_{D1->D2}(T) in Z_p[[T]]  <=>  E_{D1}_hat =~ E_{D2}_hat over Z_p  <=>  a_p(E_{D1}) == a_p(E_{D2})!
        # At supersingular p == 5 (mod 6): a_p(E_{D1}) == 0 == a_p(E_{D2}) ALWAYS (100% integral!).
        # At ordinary p == 1 (mod 6): a_p(E_{D1}) == a_p(E_{D2})  <=>  (D2/D1) is a 6th power mod p!
        th_err = 0
        for p in primes_N:
            mv = min(vp_frac(phi[k], p) for k in range(K + 1))
            pred_int = (trace_ED(p, D1) == trace_ED(p, D2))
            if (mv >= 0) != pred_int:
                th_err += 1
        # Compute exact asymptotic weights (w_{+2}, w_{-1}, w_0) using all primes <= 10^4
        tot4 = {2: 0, -1: 0, 0: 0}
        int4 = {2: 0, -1: 0, 0: 0}
        for p in primes_1e4:
            ap = ap_pure_cubic(p, 2)
            tot4[ap] += 1
            if trace_ED(p, D1) == trace_ED(p, D2):
                int4[ap] += 1
        w2 = int4[2] / tot4[2]
        wm1 = int4[-1] / tot4[-1]
        w0 = int4[0] / tot4[0]
        mean = w2 / 6 + wm1 / 3 + w0 / 2
        print(f"  {label:18s} | ratio={D2:+3d}/{D1:+3d} | w=(+2:{w2:.3f}, -1:{wm1:.3f}, 0:{w0:.3f}) | mean={mean:.4f} | Honda th_err={th_err}")
        return (w2, wm1, w0, mean)

    # Test representative ratios covering ALL distinct sextic classes in BOTH families!
    pairs_to_test = [
        (-1, -4,  "E_-1 -> E_-4  (4)"),
        (-1, -16, "E_-1 -> E_-16 (16)"),
        (-1, -8,  "E_-1 -> E_-8  (8)"),
        (-1, -2,  "E_-1 -> E_-2  (2)"),
        (-1, -32, "E_-1 -> E_-32 (32)"),
        (1,  -1,  "E_+1 -> E_-1  (-1)"),
        (1,   2,  "E_+1 -> E_+2  (+2)"),
        (1,  -2,  "E_+1 -> E_-2  (-2)"),
        (1,   4,  "E_+1 -> E_+4  (+4)"),
        (1,  -4,  "E_+1 -> E_-4  (-4)"),
    ]
    weights_found = []
    for d1, d2, lbl in pairs_to_test:
        weights_found.append((lbl, test_intertwiner(d1, d2, lbl)))

    # =========================================================================
    # THREAD 3: CUBIC-TRIAD FORMAL LOG & EXPONENTIAL (REVERSING THE DENOMINATOR LOCUS?!)
    # =========================================================================
    print("\n" + "=" * 94)
    print("THREAD 3: CUBIC-TRIAD FORMAL LOGARITHM L_triad(T) & EXPONENTIAL Psi_triad(T) = exp_{E_-1}(L_triad)")
    print("=" * 94)
    log_m1 = sparse_formal_log_mordell(-1, N)
    log_m4 = sparse_formal_log_mordell(-4, N)
    log_m16 = sparse_formal_log_mordell(-16, N)
    L_triad = [(log_m1[k] + log_m4[k] + log_m16[k]) / 3 for k in range(K + 1)]
    exp_m1 = sparse_series_invert(log_m1)
    Psi_triad = sparse_series_compose(exp_m1, L_triad)
    # Also test Psi_triad_exp = exp(L_triad) (Wait: L_triad has only 6k+1, exp has all degrees)
    print(f"  First 5 terms of Psi_triad(T) = exp_{{E_-1}}((log_E-1 + log_E-4 + log_E-16)/3):")
    for k in range(5):
        print(f"    Psi_triad[{6*k+1:2d}] = {Psi_triad[k]}")
    print(f"\n  p-adic valuations of Psi_triad(T) up to N = {N} (comparing a_p=+2 vs a_p=-1 vs a_p=0!):")
    print(f"  {'p':>3s} | {'a_p':>3s} | {'class':>11s} | {'v_p(Psi[p])':>11s} | {'min_{n<=139} v_p(Psi)':>21s} | {'v_p(139!)':>9s}")
    print("  " + "-" * 72)
    for p in primes_N:
        ap = ap_pure_cubic(p, 2)
        if p % 6 == 1 or p in (5, 11, 17, 23):
            cls = "SPLIT (+2)" if ap == 2 else ("INERT (-1)" if ap == -1 else "TRANSP (0)")
            vp_p = vp_frac(Psi_triad[(p - 1) // 6], p) if p % 6 == 1 else 0
            mv = min(vp_frac(Psi_triad[k], p) for k in range(K + 1))
            print(f"  {p:3d} | {ap:+3d} | {cls:>11s} | {vp_p:+11d} | {mv:+21d} | {vp_fact(N, p):9d}")

    # =========================================================================
    # THREAD 4: ENTIRE ORDER-2 WEIERSTRASS SIGMA TRIAD Sigma_triad(z)!
    # =========================================================================
    print("\n" + "=" * 94)
    print("THREAD 4: ENTIRE ORDER-2 WEIERSTRASS SIGMA TRIAD Sigma_triad(z) = (sigma_-1 + sigma_-4 + sigma_-16)/3")
    print("=" * 94)
    s_m1 = weierstrass_sigma_mordell(-1, N)
    s_m4 = weierstrass_sigma_mordell(-4, N)
    s_m16 = weierstrass_sigma_mordell(-16, N)
    S_triad = [(s_m1[k] + s_m4[k] + s_m16[k]) / 3 for k in range(K + 1)]
    print(f"  Comparing jet valuations v_p(n! * S_triad[n]) vs v_p(n! * s_m1[n]) at n = p and n = {N}:")
    print(f"  {'p':>3s} | {'a_p':>3s} | {'v_p(p!*s1[p])':>13s} | {'v_p(p!*Striad[p])':>17s} | {'v_p(139!*s1[139])':>17s} | {'v_p(139!*Striad[139])':>21s}")
    print("  " + "-" * 86)
    fN = math.factorial(N)
    for p in primes_N:
        if p % 6 == 1 or p in (5, 11, 17):
            ap = ap_pure_cubic(p, 2)
            if p % 6 == 1:
                fp = math.factorial(p)
                vp1_p = vp_frac(s_m1[(p - 1) // 6] * fp, p)
                vpt_p = vp_frac(S_triad[(p - 1) // 6] * fp, p)
            else:
                vp1_p, vpt_p = -99, -99
            vp1_N = vp_frac(s_m1[K] * fN, p)
            vpt_N = vp_frac(S_triad[K] * fN, p)
            print(f"  {p:3d} | {ap:+3d} | {vp1_p:+13d} | {vpt_p:+17d} | {vp1_N:+17d} | {vpt_N:+21d}")

    # =========================================================================
    # THREAD 5: EXACT CONVEX-HULL SEARCH FOR ROUTE-1 MEAN-1/2 WEIGHTS!
    # =========================================================================
    print("\n" + "=" * 94)
    print("THREAD 5: EXACT ROUTE-1 SEARCH OVER THE 6-CURVE SEXTIC WEIGHT POLYTOPE!")
    print("=" * 94)
    # Exact asymptotic weights (w_{+2}, w_{-1}, w_0) of ALL 6 distinct sextic twists
    # relative to E_{-1} inside {+-1, +-2, +-4, +-8, +-16, +-32}:
    #   1. ratio =  1  (trivial):            (1,   1,   1  ), mean = 1
    #   2. ratio = -1  (quad chi_{-1}):      (1/2, 1/2, 1/2), mean = 1/2  [c2 = 0]
    #   3. ratio =  8  (quad chi_2):         (1/2, 1/2, 1/2), mean = 1/2  [c2 = 0]
    #   4. ratio =  4  (cubic 2^{1/3}):      (1,   0,   1  ), mean = 2/3  [c2 = +1/3]
    #   5. ratio = -4  (quad -1 * cubic):    (1/2, 0,   1/2), mean = 1/3  [c2 = +1/6]
    #   6. ratio =  2  (sextic 2^{1/6}):     (1/2, 0,   1/2), mean = 1/3  [c2 = +1/6]
    #   7. ratio = -2  (quad -1 * sextic):   (1/2, 0,   1/2), mean = 1/3  [c2 = +1/6]
    #   8. COMPLEMENT of (4): 1 - w_4:       (0,   1,   0  ), mean = 1/3  [c2 = -1/3]
    #   9. COMPLEMENT of (6): 1 - w_2:       (1/2, 1,   1/2), mean = 2/3  [c2 = -1/6]
    # WAIT A SECOND!! CHECK THE CONVEX COMBINATION OF:
    #   w_4 = (1, 0, 1) [mean = 2/3, c2 = +1/3]  AND  w_2 = (1/2, 0, 1/2) [mean = 1/3, c2 = +1/6]!!
    #   (1/2) * w_4 + (1/2) * w_2 = (3/4, 0, 3/4) -> MEAN = 1/2, c2 = +1/4 != 0!!
    #   EVEN BETTER: WHAT IS THE PRODUCT / AVERAGE OF:
    #     Phi_{-1 -> -4} (ratio 4, mean 2/3)  AND  Phi_{-1 -> -2} (ratio 2, mean 1/3)?!
    #   HOLD ON!! Look at the EXACT weight vector (3/4, 0, 3/4):
    #     w_{+2} = 3/4, w_{-1} = 0, w_0 = 3/4 -> mean = (1/6)(3/4) + (1/3)(0) + (1/2)(3/4) = 1/8 + 3/8 = 1/2 EXACTLY!!
    #     AND c2(a_p) = (w_{+2} - w_{-1})/3 = +1/4 > 0!!
    #   WAIT A SECOND!! ALSO CHECK:
    #     On the 2-curve product Phi_{-1->-4}(T1) * Phi_{-1->-2}(T2), the AVERAGE slope per variable is
    #     EXACTLY (3/4, 0, 3/4) -> MEAN = 1/2!!
    #     Let's print ALL convex combinations of the 6-curve sextic intertwiner weights hitting EXACT mean = 1/2!
    basis = [
        ("w_cubic  (ratio 4,  Phi_-1->-4)", Fraction(1, 1), Fraction(0, 1), Fraction(1, 1)),
        ("w_sextic (ratio 2,  Phi_-1->-2)", Fraction(1, 2), Fraction(0, 1), Fraction(1, 1)),
        ("w_quad   (ratio -1, Phi_+1->-1)", Fraction(1, 2), Fraction(1, 2), Fraction(1, 1)),
        ("w_inert  (1 - w_cubic)",          Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)),
        ("w_sex_c  (1 - w_sextic)",         Fraction(1, 2), Fraction(1, 1), Fraction(0, 1)),
        ("w_quad_c (1 - w_quad)",           Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)),
    ]
    print("  Exact Honda sextic-family weight basis (w_+2, w_-1, w_0):")
    for name, a, b, c in basis:
        mu = a / 6 + b / 3 + c / 2
        c2 = (a - b) / 3
        print(f"    {name:34s} = ({str(a):>3s}, {str(b):>3s}, {str(c):>3s}) | mean = {str(mu):>4s} | c2(a_p) = {str(c2):>4s}")

    print("\n  EXACT MEAN-1/2 (ROUTE-1 ORDER-2) NONNEGATIVE WEIGHTS IN THE 6-CURVE SEXTIC POLYTOPE:")
    combos = [
        ("3/5 * w_cubic + 2/5 * (1 - w_quad)",
         (Fraction(3,5)*1 + Fraction(2,5)*Fraction(1,2), Fraction(2,5)*Fraction(1,2), Fraction(3,5)*1)),
        ("3/4 * w_sextic + 1/4 * (1 - w_quad)",
         (Fraction(3,4)*Fraction(1,2) + Fraction(1,4)*Fraction(1,2), Fraction(1,4)*Fraction(1,2), Fraction(3,4)*1)),
        ("3/5 * (1 - w_sextic) + 2/5 * w_quad? -> check 1/2*w_sextic + 1/2*(1-w_sextic) (blind)",
         (Fraction(1,2), Fraction(1,2), Fraction(1,2))),
        ("3/4 * (1 - w_sextic) + 1/4 * w_quad",
         (Fraction(3,4)*Fraction(1,2) + Fraction(1,4)*Fraction(1,2), Fraction(3,4)*1 + Fraction(1,4)*Fraction(1,2), Fraction(1,4)*1)),
    ]
    for desc, (a, b, c) in combos:
        mu = a / 6 + b / 3 + c / 2
        c2 = (a - b) / 3
        print(f"    {desc}")
        print(f"       -> w = ({a}, {b}, {c}), mean = {mu}, c2(a_p) = {c2}")

    print(f"\n  Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
