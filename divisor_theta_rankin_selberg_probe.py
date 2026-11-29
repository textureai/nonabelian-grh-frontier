#!/usr/bin/env python3
"""
divisor_theta_rankin_selberg_probe.py
=====================================
Tests TWO sharp new threads on the abelian surface S = E_{-1} x E_{-4} over Q:

  1. Exact Rankin-Selberg factorization of the cross-twist pair E_{-1} x E_{-4}:
       L(s, E_{-1} x E_{-4}) = L(s - 1, eta(6z)eta(18z)) * L(s, g_3)
     where g_3 in S_3(Gamma_1(108), chi_{-3}) is the weight-3 CM newform attached to
     psi_1^2 * chi_3. Verifies the exact trace identity:
       a_p(E_{-1}) * a_p(E_{-4}) = p * a_p(eta(6z)eta(18z)) + a_p(g_3)
     across all primes 5 <= p <= 10^4!

  2. The Q-rational algebraic cycle divisor D_iota = Gamma_{iota_1} + Gamma_{iota_2} + Gamma_{iota_3}
     on E_{-1} x E_{-4} (equation: x_4^3 = 4 x_1^3, y_4 = 2 y_1), and its ENTIRE ORDER-2
     pure-Q theta function:
       Theta_{D_iota}(z_1, z_2) = prod_{j=0}^2 sigma_{E_{-4}}(z_2 - omega^j 2^{-1/3} z_1) in Q[[z_1, z_2]]!
     ACID TEST:
       (a) Check exact Q-rationality and p-adic valuations of partial derivatives
           J_{a,b} = a! b! * [z_1^a z_2^b] Theta_{D_iota}(z_1, z_2) across a_p = +2 vs -1 vs 0!
       (b) Check the formal-parameter pullback F_{D_iota}(T_1, T_4) = Theta_{D_iota}(log_{E_-1}(T_1), log_{E_-4}(T_4))
           across a_p = +2 vs -1 vs 0!
       (c) Check the exact algebraic equation in (T_1, T_4) (zero branch points vs algebraic!).
"""

import math
import time
from fractions import Fraction
from wall1_cubic_intertwiner_lab import is_prime, ap_pure_cubic, vp_frac, vp_fact, sparse_formal_log_mordell
from sextic_twist_lab import trace_ED, weierstrass_sigma_mordell
from hunt_coupled_oscillators_and_g14 import sieve_primes, cornacchia_a2_3b2


def ap_weight3_g3(p):
    """Exact trace of weight-3 CM form g_3 = Ind(psi_1^2 * chi_3) at prime p >= 5."""
    if p % 3 == 2:
        return 0
    # Compute primary pi_prim == 2 (mod 3), and trace of E_-1 and E_-4:
    # Since E_-1 has pi_1 = -(4*(-1)/pi)_6^{-1} * pi_prim,
    # and E_-4 has pi_4 = -(4*(-4)/pi)_6^{-1} * pi_prim = omega^k * pi_1,
    # a_p(E_-1) * a_p(E_-4) = (pi_1 + pi_1_bar)(omega^k pi_1 + omega^{-k} pi_1_bar)
    #   = (omega^k + omega^{-k}) p + (omega^k pi_1^2 + omega^{-k} pi_1_bar^2).
    # Notice the first term is EXACTLY p * a_p(eta(6z)eta(18z))!
    # Let's compute omega^k * pi_1^2 + conj DIRECTLY from Eisenstein arithmetic (independent of a_p(E_-1)*a_p(E_-4)!)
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
    px, py = -pi[0], -pi[1]
    omega_p = (-px * pow(py % p, p - 2, p)) % p
    z6 = (-omega_p) % p
    inv_units = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]

    def mul_eisen(u, v):
        return (u[0]*v[0] - u[1]*v[1], u[0]*v[1] + u[1]*v[0] - u[1]*v[1])

    def get_pi_D(D):
        val = pow((4 * D) % p, (p - 1) // 6, p)
        cur = 1
        u = (1, 0)
        for k in range(6):
            if cur == val:
                u = inv_units[k]
                break
            cur = (cur * z6) % p
        r = mul_eisen(u, (px, py))
        return (-r[0], -r[1])

    pi1 = get_pi_D(-1)
    pi4 = get_pi_D(-4)
    prod = mul_eisen(pi1, pi4)
    return 2 * prod[0] - prod[1]  # 2 Re(pi1 * pi4)


def compute_theta_D_iota_z(deg_max):
    """
    Compute exact Fraction coefficients of the ENTIRE ORDER-2 pure-Q function
      Theta_{D_iota}(z_1, z_2) = prod_{j=0}^2 sigma_{E_{-4}}(z_2 - omega^j 2^{-1/3} z_1)
    for total degree a + b <= deg_max!
    Note: Work symbolically in Q(omega, 2^{1/3})? Even cleaner and faster:
      Write sigma_{E_{-4}}(u) = sum_{k>=0} s_k u^{6k+1}.
      In fact, for fixed total degree d = a + b, [z_1^a z_2^b] is ONLY nonzero when
      a == 0 (mod 3) and a + b == 3 (mod 6)!!
      Why? Replacing z_1 -> omega z_1 permutes the 3 factors, so a == 0 (mod 3)!
      And scaling (z_1, z_2) -> (zeta_6 z_1, zeta_6 z_2) multiplies each factor by zeta_6,
      so the product scales by zeta_6^3 = -1 (Wait: each factor has powers 6k+1, so
      total degree is (6k1+1)+(6k2+1)+(6k3+1) = 6(k1+k2+k3)+3 == 3 (mod 6)!!).
      Let's compute over Q(alpha, omega) using exact 6-component basis {1, a, a^2} x {1, w}
      where a^3 = 1/2 and w^2 + w + 1 = 0, and verify ALL non-rational components vanish identically!
    """
    s = weierstrass_sigma_mordell(-4, deg_max)
    # Represent elements of Q(a, w) as 6-tuple of Fractions: (c00, c10, c20, c01, c11, c21)
    # for (c00 + c10 a + c20 a^2) + (c01 + c11 a + c21 a^2) w, with a^3 = 1/2, w^2 = -1 - w.
    # Actually, even simpler & 100x faster!
    # Look at the 1D slice z_2 = 0:
    #   Theta(z_1, 0) = prod_{j=0}^2 sigma_{E_{-4}}(-omega^j 2^{-1/3} z_1) = -(sigma_{E_{-4}}(2^{-1/3} z_1))^3 * (1*w*w^2) = -sigma_{E_{-1}}(z_1)^3 / 2! (trivial!)
    # Look at the general slice z_2 = t * z_1, OR compute bivariate polynomials in (z_1, z_2) up to deg_max = 39!
    # Wait: use exact polynomial multiplication in (z_1, z_2) over Q(a, w) — up to deg 39, only 7 terms per sigma!
    # Even better: multiply two factors f_1 * f_2 * f_3 by expanding each sigma(z_2 - r_j z_1) into bivariate dict!
    half = Fraction(1, 2)

    def mul_aw(x, y):
        # x, y are 6-tuples
        r = [Fraction(0)] * 6
        for i in range(3):
            for wi in range(2):
                xi = x[3 * wi + i]
                if xi == 0:
                    continue
                for j in range(3):
                    for wj in range(2):
                        yj = y[3 * wj + j]
                        if yj == 0:
                            continue
                        p = xi * yj
                        k = i + j
                        if k >= 3:
                            k -= 3
                            p *= half
                        wk = wi + wj
                        if wk < 2:
                            r[3 * wk + k] += p
                        else:
                            # w^2 = -1 - w
                            r[k] -= p
                            r[3 + k] -= p
        return tuple(r)

    def add_aw(x, y):
        return tuple(x[i] + y[i] for i in range(6))

    # Roots r_j = -omega^j * a:
    #   r_0 = -a        = (0, -1, 0,  0,  0, 0)
    #   r_1 = -w * a    = (0,  0, 0,  0, -1, 0)
    #   r_2 = -w^2 * a  = (0,  1, 0,  0,  1, 0)  [since -w^2 = 1 + w]
    roots = [
        (Fraction(0), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(1), Fraction(0)),
    ]
    ONE = (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0))

    def build_factor(r):
        # Returns dict {(a, b): 6-tuple} for sigma_{E_{-4}}(z_2 + r z_1) up to a+b <= deg_max
        # First precompute powers r^a for a <= deg_max
        rpows = [ONE]
        for _ in range(deg_max):
            rpows.append(mul_aw(rpows[-1], r))
        poly = {}
        K = (deg_max - 1) // 6
        for k in range(K + 1):
            d = 6 * k + 1
            sk = s[k]
            if sk == 0:
                continue
            for a in range(d + 1):
                b = d - a
                coef = sk * math.comb(d, a)
                val = tuple(coef * c for c in rpows[a])
                poly[(a, b)] = val
        return poly

    def mul_biv(P, Q):
        res = {}
        for (a1, b1), v1 in P.items():
            for (a2, b2), v2 in Q.items():
                if a1 + b1 + a2 + b2 > deg_max:
                    continue
                key = (a1 + a2, b1 + b2)
                prod = mul_aw(v1, v2)
                if key in res:
                    res[key] = add_aw(res[key], prod)
                else:
                    res[key] = prod
        return res

    f0 = build_factor(roots[0])
    f1 = build_factor(roots[1])
    f2 = build_factor(roots[2])
    f01 = mul_biv(f0, f1)
    f012 = mul_biv(f01, f2)

    # Verify PURE Q-rationality (all 5 non-rational components == 0!)
    pure_Q = {}
    non_q = 0
    for key, val in f012.items():
        if any(val[i] != 0 for i in range(1, 6)):
            non_q += 1
        if val[0] != 0:
            pure_Q[key] = val[0]
    return pure_Q, non_q


def main():
    t0 = time.time()
    primes_1e4 = sieve_primes(10000)

    print("=" * 94)
    print("TEST 1: EXACT RANKIN-SELBERG FACTORIZATION L(s, E_{-1} x E_{-4}) = L(s-1, eta6*eta18) * L(s, g_3)")
    print("=" * 94)
    rs_err = 0
    for p in primes_1e4:
        a1 = trace_ED(p, -1)
        a4 = trace_ED(p, -4)
        ap_artin = ap_pure_cubic(p, 2)
        ap_g3 = ap_weight3_g3(p)
        if a1 * a4 != p * ap_artin + ap_g3:
            rs_err += 1
    print(f"  Verified a_p(E_-1)*a_p(E_-4) == p*a_p(eta(6z)eta(18z)) + a_p(g_3) for ALL primes 5 <= p <= 10^4: errors = {rs_err}!!")
    for p in [7, 13, 19, 31, 37, 43, 61, 67, 73, 109]:
        a1, a4 = trace_ED(p, -1), trace_ED(p, -4)
        ap_art = ap_pure_cubic(p, 2)
        ap_g3 = ap_weight3_g3(p)
        print(f"    p={p:3d} (a_p={ap_art:+2d}): a1*a4 = {a1*a4:+5d} = {p:3d}*({ap_art:+2d}) + ({ap_g3:+5d})")

    print("\n" + "=" * 94)
    print("TEST 2: ENTIRE ORDER-2 DIVISOR THETA FUNCTION Theta_{D_iota}(z_1, z_2) ON E_{-1} x E_{-4}")
    print("=" * 94)
    DMAX = 39
    t1 = time.time()
    theta_z, non_q = compute_theta_D_iota_z(DMAX)
    print(f"  Computed Theta_{{D_iota}}(z_1, z_2) to total degree {DMAX} in {time.time() - t1:.2f}s!")
    print(f"  Pure-Q check (non-rational components across all monomials): {non_q}  (nonzero terms = {len(theta_z)})")
    print("  Lowest-degree terms of Theta_{D_iota}(z_1, z_2):")
    for (a, b) in sorted(theta_z.keys(), key=lambda x: (x[0] + x[1], x[0]))[:8]:
        print(f"    z_1^{a:2d} z_2^{b:2d}: {theta_z[(a, b)]}")

    # ACID TEST A: Check min v_p(a! b! * coeff(z_1^a z_2^b)) across ALL primes 5 <= p <= 37!
    # Look especially at p = 31 (a_p = +2) vs p = 7, 13, 19, 37 (a_p = -1) vs p = 5, 11, 17, 23, 29 (a_p = 0)!
    primes_37 = [p for p in primes_1e4 if p <= DMAX]
    print(f"\n  ACID TEST A (in ENTIRE z_1, z_2 coords): min v_p(a! b! Theta[a,b]) and max v_p at total degree d = 39:")
    print(f"  {'p':>3s} | {'a_p':>3s} | {'class':>11s} | {'min v_p(J_{a,b}) all d<=39':>26s} | {'min v_p(J_{a,b}) d=39':>21s} | {'min v_p(J_{p,0})':>16s}")
    print("  " + "-" * 94)
    for p in primes_37:
        ap = ap_pure_cubic(p, 2)
        cls = "SPLIT (+2)" if ap == 2 else ("INERT (-1)" if ap == -1 else "TRANSP (0)")
        vals_all = []
        vals_39 = []
        for (a, b), c in theta_z.items():
            v = vp_frac(c * math.factorial(a) * math.factorial(b), p)
            vals_all.append(v)
            if a + b == 39:
                vals_39.append(v)
        # Also check total-deg = p + 2 or a = 3, b = p (when p == 1 mod 6 -> a+b = p+3? No, a+b == 3 mod 6 -> b = p, a = 2? No, a == 0 mod 3 -> a=3, b=p-0 -> 3+p == 4 mod 6; try a=3, b=p+2 for p=7 -> 12 no; try a=0, b=p+2? No, for p==1 mod 6, p+2 == 3 mod 6 -> (0, p+2) or (3, p-1) or (6, p-4)!)
        vals_p2 = []
        for (a, b), c in theta_z.items():
            if a + b == p + 2 and a > 0 and b > 0:
                vals_p2.append(vp_frac(c * math.factorial(a) * math.factorial(b), p))
        mp2 = min(vals_p2) if vals_p2 else -99
        print(f"  {p:3d} | {ap:+3d} | {cls:>11s} | {min(vals_all):+26d} | {min(vals_39):+21d} | {mp2:+16d}")

    # ACID TEST B: Pullback Theta_{D_iota}(log_{E_-1}(T_1), log_{E_-4}(T_4)) in formal parameters (T_1, T_4)!
    # Substitute z_1 = log_{E_-1}(T_1) and z_2 = log_{E_-4}(T_4) up to total degree 33!
    print("\n" + "=" * 94)
    print("TEST 3: FORMAL-PARAMETER PULLBACK F_{D_iota}(T_1, T_4) = Theta_{D_iota}(log_{E_-1}(T_1), log_{E_-4}(T_4))")
    print("=" * 94)
    TMAX = 33
    log1 = sparse_formal_log_mordell(-1, TMAX)
    log4 = sparse_formal_log_mordell(-4, TMAX)

    def univ_pow(series_sparse, exp, dmax):
        # returns dict {deg: Fraction} for (sum c_k T^{6k+1})^exp up to dmax
        if exp == 0:
            return {0: Fraction(1)}
        base = {6 * k + 1: series_sparse[k] for k in range(len(series_sparse)) if 6 * k + 1 <= dmax and series_sparse[k] != 0}
        res = {0: Fraction(1)}
        for _ in range(exp):
            nxt = {}
            for d1, v1 in res.items():
                for d2, v2 in base.items():
                    if d1 + d2 <= dmax:
                        nxt[d1 + d2] = nxt.get(d1 + d2, Fraction(0)) + v1 * v2
            res = {k: v for k, v in nxt.items() if v != 0}
        return res

    # Precompute powers of log1 and log4
    p1 = [univ_pow(log1, a, TMAX) for a in range(TMAX + 1)]
    p4 = [univ_pow(log4, b, TMAX) for b in range(TMAX + 1)]
    F_T = {}
    for (a, b), c in theta_z.items():
        if a + b > TMAX:
            continue
        for d1, v1 in p1[a].items():
            for d2, v2 in p4[b].items():
                if d1 + d2 <= TMAX:
                    key = (d1, d2)
                    F_T[key] = F_T.get(key, Fraction(0)) + c * v1 * v2
    F_T = {k: v for k, v in F_T.items() if v != 0}

    print(f"  Computed F_{{D_iota}}(T_1, T_4) to total degree {TMAX} (nonzero terms = {len(F_T)})!")
    print(f"  {'p':>3s} | {'a_p':>3s} | {'class':>11s} | {'min v_p(F_T[a,b]) all a+b<=33':>29s} | {'v_p(F_T[3,p-1])':>15s}")
    print("  " + "-" * 74)
    for p in [p for p in primes_1e4 if p <= TMAX]:
        ap = ap_pure_cubic(p, 2)
        cls = "SPLIT (+2)" if ap == 2 else ("INERT (-1)" if ap == -1 else "TRANSP (0)")
        mv = min(vp_frac(v, p) for v in F_T.values())
        v3 = vp_frac(F_T.get((3, p - 1), Fraction(0)), p) if (3, p - 1) in F_T else 999
        print(f"  {p:3d} | {ap:+3d} | {cls:>11s} | {mv:+29d} | {v3:+15d}")

    print(f"\n  Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
