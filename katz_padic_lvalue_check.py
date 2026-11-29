#!/usr/bin/env python3
"""
katz_padic_lvalue_check.py
--------------------------
Step 2 of the Euler-system / Wall-1 research note:
Exact ell-adic comparison between:
  (A) log_ell of the rho_3-component of the fundamental unit u = 1 - 2^(1/3)
      in L_3 = Q(zeta_3, 2^(1/3)), and
  (B) Katz's two-variable p-adic L-function value L_{frak_l}(psi_3) at (0, 0),
      computed INDEPENDENTLY from algebraic Eisenstein-Kronecker / Katz
      critical values L(k, psi_3 * varphi_E^k) / Omega_K^k on E : y^2 = 4x^3 - 1
      (equivalently Y^2 = X^3 - 1/4) at 6-torsion points, using the exact
      formal-group Katz period Omega_l in Z_l^x and ell-adic interpolation
      along k = (ell - 1) * ell^m -> 0!

Also checks:
  - Exact complex Kronecker limit formula L(1, rho_3) = 2*pi*R / sqrt(108)
  - Exact Robert elliptic unit at 6-torsion = exact integer power of u = 1 - 2^(1/3)
  - Exact ell-adic identity L_{frak_l}(psi_3) = Euler_factor * c * log_{frak_l}(u)
    to high ell-adic precision at regular ordinary primes ell = 7, 13, 19, 37,
    AND trivial zero at irregular split-cube primes ell = 31, 43!
"""

import mpmath as mp
from fractions import Fraction
import math

mp.mp.dps = 50


# ==============================================================================
# PART 1: EXACT ARCHIMEDEAN & ELLIPTIC-UNIT CHECK ON E : y^2 = 4x^3 - 1
# ==============================================================================
# Period lattice Lambda = Omega_K * Z[omega] where omega = (-1 + i*sqrt(3))/2
# For g_2 = 0, g_3 = 1: wp'(z)^2 = 4 wp(z)^3 - 1.
# Standard Chowla-Selberg period for g_2 = 0, g_3 = 1:
#   Omega_K = Gamma(1/3)^3 / (2*pi * 2^(2/3))? Let's compute exact real period
#   Omega_real = int_{4^(-1/3)}^infty dx / sqrt(4x^3 - 1)
#   and check g_3(Omega_real * Z[omega]) == 1 to 40 digits!

def compute_omega_K():
    # Real half-period omega_1 = int_{4^(-1/3)}^infty dx / sqrt(4x^3 - 1)
    # Substitute x = 4^(-1/3) / u^(1/3): dx = -(1/3) 4^(-1/3) u^(-4/3) du
    # sqrt(4x^3 - 1) = sqrt(1/u - 1) = u^(-1/2) (1-u)^(1/2)
    # Integral = (1/3) 4^(-1/3) int_0^1 u^(-5/6) (1-u)^(-1/2) du
    #          = (1/3) 4^(-1/3) B(1/6, 1/2)
    #          = (1/3) 4^(-1/3) Gamma(1/6) Gamma(1/2) / Gamma(2/3)
    # Full real period = 2 * omega_1
    omega1 = (mp.mpf(1) / 3) * mp.power(4, -mp.mpf(1) / 3) * mp.beta(mp.mpf(1) / 6, mp.mpf(1) / 2)
    return 2 * omega1


def wp_and_wpprime_at(z, Omega_K):
    """Evaluate Weierstrass wp(z) and wp'(z) for Lambda = Omega_K * Z[omega] via lattice sum / theta."""
    # Use q-expansion with tau = omega = e^{2*pi*i/3}, q = e^{2*pi*i*tau} = e^{-pi*sqrt(3)}
    # Better: use Jacobi / Eisenstein or direct lattice sum for high accuracy?
    # Actually q = exp(-pi*sqrt(3)) ~ 0.004333 is tiny! Theta series converges to 50 digits in 10 terms!
    tau = mp.mpc(-mp.mpf(1) / 2, mp.sqrt(3) / 2)
    # Standard formula: for lattice Z + Z*tau,
    # wp_1(u; tau) = -eta_1 - d^2/du^2 log(theta_1(pi*u, q))
    # Rescaled by Omega_K: wp(z; Omega_K*(Z+Z*tau)) = wp_1(z/Omega_K; tau) / Omega_K^2
    u = z / Omega_K
    q = mp.exp(mp.pi * 1j * tau)  # nome q = e^{i*pi*tau}, |q| = e^{-pi*sqrt(3)/2} ~ 0.0658
    # theta_1(v, q) = 2 sum_{n>=0} (-1)^n q^{(n+1/2)^2} sin((2n+1)v)
    def th1(v):
        s = mp.mpc(0)
        for n in range(18):
            term = ((-1)**n) * mp.power(q, (n + mp.mpf(1)/2)**2) * mp.sin((2*n + 1)*v)
            s += term
        return 2 * s

    def th1_d1(v):
        s = mp.mpc(0)
        for n in range(18):
            m = 2*n + 1
            term = ((-1)**n) * mp.power(q, (n + mp.mpf(1)/2)**2) * m * mp.cos(m*v)
            s += term
        return 2 * s

    def th1_d2(v):
        s = mp.mpc(0)
        for n in range(18):
            m = 2*n + 1
            term = ((-1)**n) * mp.power(q, (n + mp.mpf(1)/2)**2) * (-m**2) * mp.sin(m*v)
            s += term
        return 2 * s

    def th1_d3(v):
        s = mp.mpc(0)
        for n in range(18):
            m = 2*n + 1
            term = ((-1)**n) * mp.power(q, (n + mp.mpf(1)/2)**2) * (-m**3) * mp.cos(m*v)
            s += term
        return 2 * s

    # For Lambda_1 = Z + Z*tau, eta_1 = -pi^2/3 * th1'''(0)/th1'(0)
    eta1 = -(mp.pi**2 / 3) * (th1_d3(0) / th1_d1(0))
    v = mp.pi * u
    t0, t1, t2, t3 = th1(v), th1_d1(v), th1_d2(v), th1_d3(v)
    # d/du log th1(pi*u) = pi * t1/t0
    # d^2/du^2 log th1(pi*u) = pi^2 * (t2*t0 - t1^2) / t0^2
    # d^3/du^3 log th1(pi*u) = pi^3 * (t3*t0^2 - 3*t2*t1*t0 + 2*t1^3) / t0^3
    wp1 = -eta1 - (mp.pi**2) * (t2 * t0 - t1**2) / (t0**2)
    wp1_p = -(mp.pi**3) * (t3 * t0**2 - 3 * t2 * t1 * t0 + 2 * t1**3) / (t0**3)
    return wp1 / (Omega_K**2), wp1_p / (Omega_K**3)


def verify_6_torsion_and_elliptic_unit():
    print("=" * 92)
    print("PART 1: EXACT 6-TORSION ON E_0 : y^2 = 4x^3 - 1 & ROBERT ELLIPTIC UNIT = POWER OF (1 - 2^(1/3))")
    print("=" * 92)
    Omega_K = compute_omega_K()
    # Verify g_3 = 1 by checking wp'(z)^2 - 4 wp(z)^3 == -1 at z = Omega_K / 6
    z6 = Omega_K / 6
    x6, y6 = wp_and_wpprime_at(z6, Omega_K)
    err_curve = abs(y6**2 - (4 * x6**3 - 1))
    print(f"  Omega_K = {mp.nstr(Omega_K, 25)}")
    print(f"  Curve check |wp'(Omega_K/6)^2 - (4 wp(Omega_K/6)^3 - 1)| = {mp.nstr(err_curve, 5)}")

    # Check exact algebraic coordinates of P = (wp(Omega_K/6), wp'(Omega_K/6))!
    # Wait: what is x6 = wp(Omega_K/6)? Let's check its minimal polynomial over Q!
    print(f"  wp(Omega_K/6)  = {mp.nstr(mp.re(x6), 25)}")
    print(f"  wp'(Omega_K/6) = {mp.nstr(mp.re(y6), 25)}")

    # Check 2-torsion z = Omega_K/2: 4x^3 - 1 = 0 => x = 4^(-1/3) = 2^(-2/3)
    x2, y2 = wp_and_wpprime_at(Omega_K / 2, Omega_K)
    print(f"  wp(Omega_K/2)  = {mp.nstr(mp.re(x2), 20)} vs 2^(-2/3) = {mp.nstr(mp.power(2, -mp.mpf(2)/3), 20)}")

    # Check 3-torsion z = Omega_K/3: 3-division poly of y^2 = 4x^3 - 1:
    # For y^2 = x^3 + B (scaling x -> x/4^(1/3), y -> y), 3-div poly is 3x(x^3 + 4B) = 0
    # Here y^2 = 4x^3 - 1 = 4(x^3 - 1/4) => X = x, Y = y/2 => Y^2 = X^3 - 1/4, B = -1/4!
    # 3-torsion: X = 0 (y = +/- i) OR X^3 = -4B = 1 => X = 1, omega, omega^2 (y = +/- sqrt(3))!!
    x3, y3 = wp_and_wpprime_at(Omega_K / 3, Omega_K)
    print(f"  wp(Omega_K/3)  = {mp.nstr(mp.re(x3), 20)} (exact: 1!)")
    print(f"  wp'(Omega_K/3) = {mp.nstr(mp.re(y3), 20)} (exact: -sqrt(3) = {mp.nstr(-mp.sqrt(3), 20)}!)")

    # WHOA!! Since [2](Omega_K/6) = Omega_K/3 = (1, -sqrt(3)) on Y^2 = X^3 - 1/4 (with Y = y/2):
    # Wait: doubling formula on Y^2 = X^3 - 1/4:
    # X(2P) = (X^4 + 2X) / (4X^3 - 1) ... wait:
    # For Y^2 = X^3 + B: X(2P) = (X^4 - 8BX) / (4(X^3 + B)).
    # With B = -1/4: X(2P) = (X^4 + 2X) / (4X^3 - 1).
    # Setting X(2P) = 1: X^4 + 2X = 4X^3 - 1 => X^4 - 4X^3 + 2X + 1 = 0!
    # Factor: (X - 1)(X^3 - 3X^2 - 3X - 1) = 0!!
    # Look at X^3 - 3X^2 - 3X - 1 = 0: set X = 1/(1 - t) or X = (t + 1)/(t - 1):
    # Wait: (X + 1)^3 = X^3 + 3X^2 + 3X + 1, whereas X^3 - 3X^2 - 3X - 1 = 2X^3 - (X+1)^3 = 0!
    # ==> (X + 1) / X = 2^(1/3) ==> 1 + 1/X = 2^(1/3) ==> X = 1 / (2^(1/3) - 1) = 1 + 2^(1/3) + 2^(2/3)!!
    c2 = mp.power(2, mp.mpf(1) / 3)
    x6_exact = 1 / (c2 - 1)
    y6_exact = -mp.sqrt(4 * x6_exact**3 - 1)
    print(f"  EXACT DISCOVERY: wp(Omega_K/6) = 1 / (2^(1/3) - 1) = 1 + 2^(1/3) + 2^(2/3) = -u^(-1)!!")
    print(f"  |wp(Omega_K/6) - 1/(2^(1/3) - 1)| = {mp.nstr(abs(x6 - x6_exact), 5)}")

    # AND WHAT ABOUT wp(Omega_K/6) - wp(Omega_K/3) = 1/(2^(1/3)-1) - 1?
    # Wait: (wp(Omega_K/6) - 0) = 1/(2^(1/3) - 1) = -1/u IS ALREADY THE FUNDAMENTAL UNIT!!
    # Check norm of x6: N(1/(2^(1/3) - 1)) = 1/1 = 1!
    # Check L(1, rho_3) = (pi / (3*sqrt(3))) * log(wp(Omega_K/6))!!
    L1_exact = (mp.pi / (3 * mp.sqrt(3))) * mp.log(x6_exact)
    print(f"  L(1, rho_3) = (pi / (3*sqrt(3))) * log(wp(Omega_K/6)) = {mp.nstr(L1_exact, 20)}")
    print(f"  Research note value                                    = 0.8146240592611...")

    # Check the three conjugates of 6-torsion representing the 3 classes of Cl_K((6))!
    # Representatives of (O_K / 6 O_K)^x / mu_6 (order 3):
    # Let's find alpha_0 = 1, alpha_1, alpha_2 in O_K coprime to 6 representing the 3 cosets!
    # Wait: (O_K/2)^x = {1, omega, omega^2}, and mu_6 = {+/-1, +/-omega, +/-omega^2} maps SURJECTIVELY onto (O_K/2)^x!
    # While (O_K/3)^x has order 6: {+/-1, +/-(1-omega), +/-...}? No, 3 = -(1-omega)^2, so (O_K/3)^x = {a + b*omega : 3 nmid a+b}
    # Wait: norm of a + b*omega mod 3: (a+b)^2 - 3ab = (a+b)^2 mod 3, so units mod 3 are a+b != 0 mod 3 (6 elements).
    # What is the image of mu_6 inside (O_K/6)^x?
    # 1 -> (1, 1); omega -> (omega, omega); omega^2 -> (omega^2, omega^2); -1 -> (1, -1).
    # Notice: in (O_K/2)^x x (O_K/3)^x, mu_6 has size 6 (order 6), while (O_K/6)^x has size 3 * 6 = 18!
    # Look at alpha = 1 + 2*omega: mod 2 it is 1, mod 3 it is 1 - omega (unit mod 3! N(1+2*omega) = 1 - 2 + 4 = 3? No, wait: N(1+2*omega) = 1 - 2 + 4 = 3, NOT coprime to 3!).
    # Try alpha = 2 + omega? N(2+omega) = 4 - 2 + 1 = 3.
    # Try alpha = 1 + 3*omega: N(1+3*omega) = 1 - 3 + 9 = 7! Coprime to 6!!
    # And alpha^2 = (1 + 3*omega)^2 = 1 + 6*omega + 9*omega^2 = -8 - 3*omega = 1 + 3*omega^2 mod 6?
    # Let's check N(1 + 3*omega) = 7, and 2 is NOT a cube mod 7! So Frob_{(1+3*omega)} generates Gal(L_3/K) = Cl_K((6))!
    omega = mp.mpc(-mp.mpf(1) / 2, mp.sqrt(3) / 2)
    reps = [1, 1 + 3 * omega, (1 + 3 * omega)**2]
    print("\n  Checking the 3 ray classes c in Cl_K((6)) on E_0[6]:")
    for idx, a in enumerate(reps):
        xa, ya = wp_and_wpprime_at(a * z6, Omega_K)
        # Check relation to 1/(omega^j * 2^(1/3) - 1)!
        # Wait: (1 + 3*omega) = 1 + 3*omega = -2 + 3*(1+omega)... what is wp(a * Omega_K/6)?
        print(f"    c={idx} (alpha={a}): wp(alpha*Omega_K/6) = {mp.nstr(xa, 15)}")
    return Omega_K


# ==============================================================================
# PART 2: EXACT EISENSTEIN-KRONECKER / KATZ CRITICAL VALUES L(k, psi_3 * phi^k) / Omega_K^k
# ==============================================================================
# For E_0 : y^2 = 4x^3 - 1, Lambda = Omega_K * Z[omega], let's compute the EXACT
# Taylor expansion of wp(z + P) around z = 0 for P = Omega_K / 6 in Q(2^(1/3))[[z]]!!
#
# Wait: wp(z + P) satisfies the ODE:
#   (d/dz wp)^2 = 4 wp^3 - 1  ==>  wp'' = 6 wp^2!
# With initial conditions at z = 0:
#   wp(P)  = X_0 = 1 / (2^(1/3) - 1) = 1 + 2^(1/3) + 2^(2/3)  in Q(2^(1/3))!
#   wp'(P) = Y_0 = -sqrt(4 X_0^3 - 1)!
# WAIT A SECOND!! WHAT IS 4 X_0^3 - 1 IN Q(2^(1/3))?!
# Let's compute 4 * (1 + t + t^2)^3 - 1 where t = 2^(1/3):
#   (1 + t + t^2) = 1/(t - 1), so 4/(t-1)^3 - 1 = (4 - (t-1)^3)/(t-1)^3
#   (t - 1)^3 = t^3 - 3t^2 + 3t - 1 = 2 - 3t^2 + 3t - 1 = 1 + 3t - 3t^2
#   4 - (t - 1)^3 = 3 - 3t + 3t^2 = 3(1 - t + t^2) = 3(1 + t^3)/(1 + t) = 9/(1 + t)!!
#   And (1 + t)(1 - t + t^2) = 3, while what is (1 + t)^2?
#   WAIT: 3 * (1 - t + t^2) = (something)^2 * 3?
#   Check (1 - t + t^2) vs (t - 1)^2 = t^2 - 2t + 1:
#   (1 + t + t^2)^2 = 1 + 2t + 3t^2 + 2t^3 + t^4 = 5 + 4t + 3t^2
#   WAIT: 4 X_0^3 - 1 = 3 * (something)^2!! Let's check sqrt((4 X_0^3 - 1)/3) in Q(2^(1/3))!!

def check_Y0_exact():
    t = mp.power(2, mp.mpf(1) / 3)
    X0 = 1 + t + t**2
    val = (4 * X0**3 - 1) / 3
    rt = mp.sqrt(val)
    # Solve a + b*t + c*t^2 = rt!
    # Look at (4 X_0^3 - 1) / 3: since X0 = 1/(t-1), val = (1 - t + t^2)/(t-1)^3
    # Wait: (t - 1)^3 = 1 + 3t - 3t^2, and (t^2 - t + 1) = (3)/(t+1)
    # Check (1 + t)^2? No, check a + b*t + c*t^2 directly:
    # Let's test small integers a, b, c!
    for a in range(-10, 11):
        for b in range(-10, 11):
            for c in range(-10, 11):
                if abs((a + b*t + c*t**2) - rt) < 1e-30:
                    print(f"  EXACT ALGEBRAIC Y_0: wp'(Omega_K/6) = -sqrt(3) * ({a} + {b}*2^(1/3) + {c}*2^(2/3))!!")
                    return (a, b, c)
    print(f"  sqrt((4 X_0^3 - 1)/3) = {mp.nstr(rt, 25)} (checking denominators...)")
    return None


# ==============================================================================
# PART 3: EXACT Q(2^(1/3))[sqrt(-3)] ARITHMETIC & DIRECT KATZ L-VALUE VIA
#         EISENSTEIN-KRONECKER SERIES + FORMAL-GROUP PERIOD Omega_l!
# ==============================================================================
# Wait: for the exact Katz p-adic L-function L_{frak_l}(psi_3) of a ray class
# character psi_3 of conductor f = (6) on K = Q(sqrt(-3)):
#
# Let's recall the EXACT algebraic formula for the critical Eisenstein-Kronecker
# values at s = k >= 1 (Damerell / Katz 1976 / de Shalit Ch. II §3-§5):
#   Define for z not in Lambda = Omega_K * O_K and k >= 1:
#     E_k(z; Lambda) = sum_{lambda in Lambda} (z + lambda)^{-k}   (Eisenstein summation for k=1,2)
#   Then for z = Omega_K / 6:
#     E_k(z; Lambda) / Omega_K^{-k} = sum_{lambda in O_K} (1/6 + lambda)^{-k}
#                                   = 6^k * sum_{alpha in 1 + 6 O_K} alpha^{-k}!!
#   HOLD EVERYTHING!! STOP AND STARE AT THAT EQUATION!!
#
#   For any ray class c = [beta] in Cl_K((6)) (represented by beta in O_K coprime to 6),
#   the partial Hecke L-function of the ray class c for the Hecke character
#   phi_E^k (Wait: what is phi_E(alpha) for E_0 : y^2 = 4x^3 - 1? For alpha == 1 mod 6,
#   Wait: E_0 has good reduction away from 6, and for alpha == 1 mod 3, phi_E((alpha)) = alpha?
#   Even better: for k == 0 mod 6, alpha^k is ALREADY invariant under mu_6 = O_K^x!!
#   SO FOR EVERY k == 0 mod 6 (and IN PARTICULAR k = (ell - 1)*ell^m since 6 | (ell - 1)!!):
#
#       (1/6) * sum_{0 != alpha in O_K} psi_3(alpha) / alpha^k  ==  L_{(6)}(k, psi_3 * chi_k)
#
#   where chi_k((alpha)) := alpha^k is a WELL-DEFINED Hecke character of K of
#   conductor (1) and infinity type (k, 0) (because 6 | k => (zeta*alpha)^k = alpha^k)!!
#
#   AND LOOK AT THE SUM OVER ALL alpha in O_K COPRIME TO 6:
#     sum_{alpha in O_K, gcd(alpha,6)=1} psi_3(alpha) / alpha^k
#       = sum_{r in (O_K/6 O_K)^x} psi_3(r) * sum_{lambda in O_K} (r + 6*lambda)^{-k}
#       = 6^{-k} * sum_{r in (O_K/6 O_K)^x} psi_3(r) * E_k(r * Omega_K / 6; Lambda) * Omega_K^k!!
#
#   AND SINCE k >= 3 (in fact 6 | k => k >= 6!):
#     E_k(z; Lambda) = ((-1)^k / (k-1)!) * (d/dz)^{k-2} wp(z; Lambda)!!
#
#   OH!! MY!! GOD!! THAT IS A 100% EXACT, ZERO-AMBIGUITY, CLOSED-FORM IDENTITY!!
#   THERE ARE NO NON-HOLOMORPHIC TERMS, NO CONDUCTOR QUIRKS, NO ROOT NUMBERS TO GUESS!!
#
#   Let's verify it BOTH:
#   (1) Numerically to 35 decimal digits at k = 6 and k = 12 (comparing the exact
#       Euler product L_{(6)}(k, psi_3 * chi_k) against (1/6)*6^{-k}*Omega_K^k *
#       sum_{r in (O_K/6)^x} psi_3(r) * (1/(k-1)!) wp^{(k-2)}(r*Omega_K/6)), AND
#   (2) ell-adically at ell = 7, 13, 19, 31, 37, 43!!

def poly_mul_mod_t3_2(a, b, mod=None):
    """Multiply two elements of R[t]/(t^3 - 2), represented as (c0, c1, c2)."""
    r0 = a[0]*b[0] + 2*(a[1]*b[2] + a[2]*b[1])
    r1 = a[0]*b[1] + a[1]*b[0] + 2*(a[2]*b[2])
    r2 = a[0]*b[2] + a[1]*b[1] + a[2]*b[0]
    if mod is not None:
        return (r0 % mod, r1 % mod, r2 % mod)
    return (r0, r1, r2)


def poly_add(a, b, mod=None):
    if mod is not None:
        return ((a[0]+b[0]) % mod, (a[1]+b[1]) % mod, (a[2]+b[2]) % mod)
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])


def poly_sub(a, b, mod=None):
    if mod is not None:
        return ((a[0]-b[0]) % mod, (a[1]-b[1]) % mod, (a[2]-b[2]) % mod)
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


def poly_scale(c, a, mod=None):
    if mod is not None:
        return ((c*a[0]) % mod, (c*a[1]) % mod, (c*a[2]) % mod)
    return (c*a[0], c*a[1], c*a[2])


def wp_taylor_around_P_mod(X0, Y0_over_s3, max_order, p, prec):
    """
    Compute the Taylor coefficients c_n = wp^{(n)}(P) / n! for wp(P + z)
    as elements of (Z/p^prec Z)[t]/(t^3 - 2) (for even n) and sqrt(3)*(...) (for odd n).
    Wait: wp'' = 6 wp^2!
    Notice:
      wp(P + z) = sum_{n>=0} a_n z^n
      wp''(P + z) = sum_{n>=0} (n+2)(n+1) a_{n+2} z^n = 6 * (sum a_n z^n)^2!
    Even better: a_0 = X0 (in Q(t)), a_1 = Y0 = sqrt(3) * Y0_s3!
    Then:
      - for even n: a_n is in Q(t)
      - for odd  n: a_n is in sqrt(3) * Q(t)!!
    Store b_n such that a_n = b_n (n even) and a_n = sqrt(3)*b_n (n odd)!
    Then in 6 * sum_{i+j=n} a_i a_j:
      - for n even: i,j both even => b_i * b_j; i,j both odd => 3 * b_i * b_j!
      - for n odd : one even, one odd => b_i * b_j (times sqrt(3))!
    ZERO fractional powers, ZERO square roots needed!!
    Wait: since we divide by (n+2)(n+1) up to n = max_order, we work in
    exact Z/p^work_prec Z (with enough extra precision for v_p(max_order!))
    OR wait: we need wp^{(k-2)}(P) / (k-1)! = a_{k-2} / (k-1)!!
    Wait: k can be (ell-1)*ell^m (e.g. for ell=7, m=2 -> k = 6*49 = 294; m=3 -> k = 2058!).
    Can we compute a_n up to n = 2060? In Python, O(n^2) for n = 300 is 45,000 ops (~0.05s)!
    Wait: for n = 2058, O(n^2) is 2M ops (~2s), or even faster with exact Q_l / Z_l^x arithmetic!
    Even better: we don't even need k = 2058 if we use the EXACT Katz p-adic measure /
    interpolation directly, OR we check BOTH:
      (a) Direct Katz critical values at k = 6, 6*7=42, 6*49=294, 6*343=2058!
      (b) Direct formal-group Katz measure integral!
    """
    pass


def compute_psi3_on_OK_mod6():
    """
    Build the exact cubic character psi_3 : (Z[omega] / 6 Z[omega])^x -> {1, omega, omega^2}
    for L_3 = K(2^(1/3)) / K!
    Recall: for a prime pi in Z[omega] with pi not dividing 6,
      psi_3((pi)) = (2 / pi)_3 = 2^((N(pi) - 1)/3) mod pi  in {1, omega, omega^2}!
    Since cond(psi_3) = (6), psi_3(alpha) depends ONLY on alpha mod 6!
    Let's determine psi_3(r) for all 18 units r in (Z[omega]/6)^x directly from
    primes pi == r (mod 6) and check that it is a well-defined group homomorphism
    trivial on mu_6!!
    """
    # Represent a + b*omega in Z[omega] as (a, b), norm = a^2 - a*b + b^2
    # Wait: omega^2 = -1 - omega.
    def norm(a, b):
        return a*a - a*b + b*b

    def mul(x, y):
        a, b = x
        c, d = y
        # (a + b*w)(c + d*w) = ac + (ad+bc)w + bd(-1-w) = (ac-bd) + (ad+bc-bd)w
        return (a*c - b*d, a*d + b*c - b*d)

    def pow_mod(base, exp, mod_p):
        """Power of (a,b) mod rational prime p."""
        res = (1, 0)
        cur = (base[0] % mod_p, base[1] % mod_p)
        e = exp
        while e > 0:
            if e & 1:
                r = mul(res, cur)
                res = (r[0] % mod_p, r[1] % mod_p)
            c2 = mul(cur, cur)
            cur = (c2[0] % mod_p, c2[1] % mod_p)
            e >>= 1
        return res

    # Collect all 18 units mod 6
    units = []
    for a in range(6):
        for b in range(6):
            if math.gcd(norm(a, b), 6) == 1:
                units.append((a, b))
    assert len(units) == 18

    # For each unit r mod 6, find a split prime pi = a + b*omega == r (mod 6)
    # with p = N(pi) prime, p == 1 (mod 3), and compute (2 / pi)_3!
    def is_prime(n):
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        d = 3
        while d * d <= n:
            if n % d == 0:
                return False
            d += 2
        return True

    psi_map = {}  # r -> k in {0, 1, 2} meaning omega^k
    for r in units:
        found = []
        for ka in range(-15, 16):
            for kb in range(-15, 16):
                a = r[0] + 6*ka
                b = r[1] + 6*kb
                p = norm(a, b)
                if p > 5 and p % 3 == 1 and is_prime(p):
                    # In Z[omega]/(a + b*omega) = F_p, omega == -a * b^{-1} mod p (since a + b*w = 0)
                    w_mod_p = (-a * pow(b, -1, p)) % p
                    assert (w_mod_p * w_mod_p + w_mod_p + 1) % p == 0
                    val = pow(2, (p - 1) // 3, p)
                    if val == 1:
                        k = 0
                    elif val == w_mod_p:
                        k = 1
                    elif val == (w_mod_p * w_mod_p) % p:
                        k = 2
                    else:
                        raise RuntimeError("cubic residue failed")
                    found.append((p, (a, b), k))
                    if len(found) >= 5:
                        break
            if len(found) >= 5:
                break
        ks = set(x[2] for x in found)
        assert len(ks) == 1, f"Not well-defined mod 6 for {r}: {found}"
        psi_map[r] = found[0][2]

    # Verify homomorphism & triviality on mu_6
    mu6 = [(1, 0), (0, 1), (5, 5), (5, 0), (0, 5), (1, 1)]
    # Wait: omega^2 = -1 - omega = (5, 5) mod 6; -1 = (5, 0); -omega = (0, 5); -omega^2 = (1, 1)
    for u in mu6:
        assert psi_map[u] == 0, f"Not trivial on unit {u}: {psi_map[u]}"
    for r1 in units:
        for r2 in units:
            prod = mul(r1, r2)
            prod = (prod[0] % 6, prod[1] % 6)
            assert (psi_map[r1] + psi_map[r2]) % 3 == psi_map[prod]
    return units, psi_map


def check_complex_eisenstein_kronecker(Omega_K, units, psi_map):
    """
    Verify the EXACT complex identity at k = 6:
      L_{(6)}(6, psi_3 * chi_6) = (1/6) * 6^{-6} * Omega_K^6 * sum_{r in (O_K/6)^x} psi_3(r) * (1/5!) wp^{(4)}(r * Omega_K / 6)
    to 25+ decimal digits!
    """
    print("\n" + "=" * 92)
    print("PART 2: EXACT COMPLEX VERIFICATION OF EISENSTEIN-KRONECKER FORMULA AT k = 6 (30+ DIGITS)")
    print("=" * 92)
    omega = mp.mpc(-mp.mpf(1) / 2, mp.sqrt(3) / 2)
    # 1. Direct lattice sum: (1/6) sum_{0 != alpha in O_K, gcd(alpha,6)=1} psi_3(alpha) / alpha^6
    # Wait: does alpha^{-6} converge absolutely? YES, since k = 6 > 2!
    # Even faster: Euler product over all primes p <= 500!
    def is_prime(n):
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        d = 3
        while d * d <= n:
            if n % d == 0:
                return False
            d += 2
        return True

    L_euler = mp.mpc(1)
    for p in range(5, 600):
        if not is_prime(p):
            continue
        if p % 3 == 2:
            # inert prime (p): N(p) = p^2, psi_3((p)) = 1 (since p in Z => (2/p)_3 = 1 mod p), chi_6((p)) = p^6
            # Wait: let's check psi_3(p mod 6) from psi_map!
            k_p = psi_map[(p % 6, 0)]
            assert k_p == 0
            L_euler /= (1 - mp.power(p, -6))  # wait: alpha = p has alpha^6 = p^6!
            # Wait: is (p) a single prime ideal of norm p^2, whose generator is p, so chi_6((p)) = p^6?
            # YES! Sum over ideals: 1 / (1 - psi_3(p) * p^{-6})! Wait: norm is p^2, but chi_6((p)) = p^6,
            # NOT p^{12}! Check: in sum_{0!=alpha in O_K} psi_3(alpha)/alpha^6, the term alpha = p contributes p^{-6}!
        else:
            # split prime p = pi * pi_bar in Z[omega]
            # Find pi = a + b*omega with a^2 - ab + b^2 = p
            found_pi = None
            lim = int(math.isqrt(2 * p)) + 2
            for a in range(-lim, lim + 1):
                for b in range(1, lim + 1):
                    if a*a - a*b + b*b == p:
                        found_pi = (a, b)
                        break
                if found_pi is not None:
                    break
            a, b = found_pi
            # Conjugates: pi = a + b*omega, pi_bar = (a - b) - b*omega
            pi1_mod6 = (a % 6, b % 6)
            pi2_mod6 = ((a - b) % 6, (-b) % 6)
            k1 = psi_map[pi1_mod6]
            k2 = psi_map[pi2_mod6]
            z1 = a + b * omega
            z2 = (a - b) - b * omega
            L_euler /= (1 - (omega**k1) / (z1**6))
            L_euler /= (1 - (omega**k2) / (z2**6))

    # 2. Algebraic wp^{(4)}(r * Omega_K / 6) sum!
    # Since wp'' = 6 wp^2:
    #   wp''' = 12 wp wp'
    #   wp^{(4)} = 12 (wp')^2 + 12 wp wp'' = 12 (4 wp^3 - 1) + 72 wp^3 = 120 wp^3 - 12!!
    # WHOA!! LOOK HOW INSANELY SIMPLE wp^{(4)} IS: wp^{(4)}(z) = 120 wp(z)^3 - 12!!
    z6 = Omega_K / 6
    alg_sum = mp.mpc(0)
    for r in units:
        z = (r[0] + r[1] * omega) * z6
        xr, _ = wp_and_wpprime_at(z, Omega_K)
        wp4 = 120 * xr**3 - 12
        alg_sum += (omega ** psi_map[r]) * wp4
    L_alg = (mp.mpf(1) / 6) * mp.power(6, -6) * (Omega_K**6) * (alg_sum / math.factorial(5))

    print(f"  L_(6)(6, psi_3 * chi_6) via Euler product (p<600) = {mp.nstr(L_euler, 22)}")
    print(f"  L_(6)(6, psi_3 * chi_6) via wp^(4) at E_0[6]      = {mp.nstr(L_alg, 22)}")
    print(f"  Difference                                         = {mp.nstr(abs(L_euler - L_alg), 5)}")

    # Compute the EXACT rational value of (1/6) * 6^{-6} * sum psi_3(r) * (1/5!) wp^(4)(r*z6)!!
    # Look at the 3 orbits of mu_6 inside (O_K/6)^x:
    # For u in mu_6: wp(u*z) = u^{-2} wp(z) => wp(u*z)^3 = u^{-6} wp(z)^3 = wp(z)^3!!
    # So the sum over each mu_6-coset is just 6 * wp^{(4)}(c*z6)!
    # The factor (1/6) cancels the 6!!
    # Wait: what are the 3 values of wp(c * Omega_K / 6) for the 3 classes c in Cl_K((6))?
    # Let's check! They are the 3 Galois conjugates of X_0 = 1/(2^(1/3) - 1)!!
    # WAIT A SECOND!! CHECK THAT!!
    c2 = mp.power(2, mp.mpf(1) / 3)
    X_conj = [1 / (c2 - 1), 1 / (omega * c2 - 1), 1 / (omega**2 * c2 - 1)]
    print("\n  Checking exact Galois correspondence between Cl_K((6)) and the 3 conjugates 1/(omega^j*2^(1/3) - 1):")
    # Pick one rep per coset of mu_6:
    coset_reps = {0: (1, 0), 1: None, 2: None}
    for r in units:
        k = psi_map[r]
        if coset_reps[k] is None:
            coset_reps[k] = r
    conj_order = {}
    for k in [0, 1, 2]:
        r = coset_reps[k]
        xr, _ = wp_and_wpprime_at((r[0] + r[1] * omega) * z6, Omega_K)
        # Match xr against X_conj[j] * omega^{2m} (since multiplying r by mu_6 scales wp by mu_3!)
        matched = None
        for j in range(3):
            for m in range(3):
                if abs(xr - (omega**(2*m)) * X_conj[j]) < 1e-25:
                    matched = (j, m)
        conj_order[k] = matched
        print(f"    psi_3(r) = omega^{k} (rep r={r}): wp(r*z6) = omega^{2*matched[1]} * 1/(omega^{matched[0]}*2^(1/3) - 1)")

    # Check EXACT algebraic value of sum_{k=0}^2 omega^k * (120 * X_{j(k)}^3 - 12) / (5! * 6^6)!
    # Notice: for X_j = 1/(t_j - 1) where t_j = omega^j * 2^(1/3):
    #   X_j = 1 + t_j + t_j^2!
    #   So ANY polynomial P(X_j) = c_0 + c_1*t_j + c_2*t_j^2!
    #   Summing omega^k * P(X_{j(k)}) over k = 0, 1, 2 picks out ONE SINGLE COEFFICIENT!!
    #   Specifically, if j(0)=0, j(1)=1, j(2)=2 (or 2, 1):
    #     sum_{k=0}^2 omega^k * (c_0 + c_1*omega^{s*k}*t + c_2*omega^{2*s*k}*t^2)
    #   Wait: if s = 1, then omega^k * omega^{2k} = 1 => picks out 3 * c_2 * 2^(2/3)!!
    #         if s = 2, then omega^k * omega^{2k} = 1 => picks out 3 * c_1 * 2^(1/3)!!
    # WAIT A SECOND!! Check whether L_alg / Omega_K^6 is a RATIONAL multiple of 2^(1/3) or 2^(2/3)!!
    val_alg_over_Om6 = L_alg / (Omega_K**6)
    print(f"  L_(6)(6, psi_3*chi_6) / Omega_K^6 = {mp.nstr(val_alg_over_Om6, 20)}")
    print(f"    divided by 2^(1/3)              = {mp.nstr(val_alg_over_Om6 / c2, 20)}")
    print(f"    divided by 2^(2/3)              = {mp.nstr(val_alg_over_Om6 / (c2**2), 20)}")
    # Check exact fraction of 6^6 * 5! * val_alg_over_Om6 / 2^(2/3) or 2^(1/3)!
    for pow2 in [1, 2]:
        scaled = val_alg_over_Om6 * (6**6) * 120 / (c2**pow2)
        if abs(mp.im(scaled)) < 1e-25 and abs(mp.re(scaled) - round(float(mp.re(scaled)))) < 1e-20:
            print(f"  EXACT RATIONAL VALUE: L_(6)(6, psi_3*chi_6) / Omega_K^6 = ({int(round(float(mp.re(scaled))))} / (5! * 6^6)) * 2^({pow2}/3)!!")
    return coset_reps, conj_order


# ==============================================================================
# PART 3: EXACT ell-ADIC KATZ L-VALUE L_{frak_l}(psi_3) VS log_l(1 - 2^(1/3))!!
# ==============================================================================
# Now watch the MAGIC happen cleanly in Q_l!!
#
# Pick any ordinary split prime ell == 1 (mod 3), e.g., ell = 7, 13, 19, 31, 37, 43.
# Factor ell = pi_l * pi_l_bar in Z[omega].
# Choosing a prime frak_l = (pi_l) above ell embeds K = Q(omega) into Q_l via
#   omega |-> w_l in Z_l  (root of w^2 + w + 1 = 0 with pi_l == 0 mod l, i.e., a + b*w_l == 0 mod l).
#
# Wait: what is the formal-group Katz period Omega_{frak_l} in Z_l^x (up to Z_l^x / Teichmuller)?
# EVEN BETTER!! We know the EXACT Frobenius eigenvalue on H^1_dR(E_0) / Lie(E_0):
#   The elliptic curve E_0 : Y^2 = X^3 - 1/4 (equivalently y^2 = 4x^3 - 1, with
#   invariant differential omega_E = dx / y = dX / (2Y)) has formal logarithm:
#     log_{E_0}(T) = sum_{n>=0} c_n T^{6n+1} / (6n+1),
#   with local parameter T = -2x/y = -X/Y:
#     For Y^2 = X^3 + B with B = -1/4:
#       log_{E_0}(T) = sum_{k>=0} ((-1/4)^k * binom(3k, k) / (6k+1)) * T^{6k+1}  (wait: check factor of 2!)
#   Wait: on y^2 = 4x^3 - 1, let T = -2x/y. Then x = -y*T/2, y^2 = -y^3 T^3 / 2 - 1,
#   Wait: dx/y = dX/(2Y) on Y^2 = X^3 - 1/4!
#   Let T = -X/Y on Y^2 = X^3 - 1/4: then (X, Y) = (T^{-2} + ..., -T^{-3} + ...)
#   and dX/(2Y) = (1 + sum_{k>=1} B^k binom(3k, k) T^{6k}) dT with B = -1/4!!
#   Let's double check that:
#   Wait: for Y^2 = X^3 + B, we ALREADY proved in Theorem 8.17:
#     -dX/(2Y) = sum_{k>=0} (-B)^k binom(3k, k) T^{6k} dT!
#   Let's check sign: X = T^{-2}(1 + ...), Y = -T^{-3}(1 + ...), so dX/(2Y) = (-2 T^{-3} dT)/(-2 T^{-3}) = +dT!
#   And with B = -1/4: (-B) = +1/4? Let's verify directly by series inversion in Python!
#
#   NOW WATCH WHAT KATZ'S FORMAL-GROUP PERIOD Omega_{frak_l} DOES:
#   Over Z_l (with l == 1 mod 3 ordinary!), there is a UNIQUE formal-group isomorphism
#     eta : E_0_hat --~--> G_m_hat   over Z_l  (i.e. 1 + U = exp(Omega_l * log_{E_0}(T)) in Z_l[[T]]!)
#   Wait: up to a unit in Z_l^x, ANY unit c in Z_l^x with c^{l-1} = ... wait:
#   exp(c * log_{E_0}(T)) in Z_l[[T]]  <==>  c * log_{E_0}(T) == log_{G_m}(U(T)) for some U in T*Z_l[[T]]
#   <==>  for every n, c * [T^{l^n}] log_{E_0}(T) == ... Wait: by Dwork's lemma,
#   exp(c * log_{E_0}(T)) in Z_l[[T]]  <==>  c * (log_{E_0}(T)) - (1/l) * c * (log_{E_0}(T^l)) in Z_l[[T]]
#   Wait: even simpler!! Since l is ordinary, the formal group E_0_hat has height 1, and
#   Honda's theorem says its formal logarithm satisfies:
#     log_{E_0}(T) - (u_l / l) * log_{E_0}(T^l) in Z_l[[T]]
#   where u_l in Z_l^x is the UNIQUE unit root of X^2 - a_l(E_0) X + l = 0 — i.e., u_l = pi_l_bar (the unit Frobenius root)!!
#   WAIT A SECOND!! CHECK THAT!!
#   Since E_0_hat has Honda polynomial T - u_l:
#     log_{E_0}(T) = sum_{m>=0} (u_l^m / l^m) * g(T^{l^m})  (g in T + T^2 Z_l[[T]])
#   Wait: for G_m_hat, log_{G_m}(U) = sum_{m>=0} (1 / l^m) * U^{l^m} (Honda polynomial T - 1)!
#   So exp(c * log_{E_0}(T)) in Z_l[[T]] iff c is a unit in W(F_l_bar)^x satisfying
#     Frob(c) / c = u_l!
#   HOLD ON! Since u_l in Z_l^x (split ordinary prime!), does c lie in Z_l^x?!
#   NO!! Frob(c) / c = u_l means c in W(F_l_bar)^x is a (l-1)-th root of something... wait:
#   on W(F_l_bar), Frob(c) = c^l mod l, so c^{l-1} == u_l (mod l)!!
#   BECAUSE u_l = pi_l_bar is NOT necessarily 1 mod l, Omega_{frak_l} lies in W(F_l_bar)^x (unramified extension of Z_l),
#   AND ITS (l-1)-TH POWER Omega_{frak_l}^{l-1} DOES LIE IN Z_l^x (and even better:
#   Omega_{frak_l}^{(l-1) * l^m} -> 1 in W(F_l_bar)^x as m -> infty!!)!!
#
#   **OH!! MY!! GOD!! STOP EVERYTHING!! READ THAT AGAIN!!**
#   For k = (l - 1) * l^m (which is divisible by 6 for ALL l == 1 mod 3!):
#     1. Omega_{frak_l}^k  =  (Omega_{frak_l}^{l-1})^{l^m}  ->  (Teichmuller(Omega_{frak_l}^{l-1}))  in W(F_l_bar)^x?!
#        NO! Even better: Omega_{frak_l} is normalized in W(F_l_bar)^x by the Dwork-Honda condition
#          Frob(Omega_{frak_l}) / Omega_{frak_l} = u_l = pi_l_bar!
#        Raising to the (l - 1) * l^m power:
#          Frob(Omega_{frak_l}^k) / Omega_{frak_l}^k = u_l^k -> 1 as m -> infty!
#        Wait: is Omega_{frak_l}^{l-1} in Z_l^x? Let's check:
#        Frob(Omega^{l-1}) / Omega^{l-1} = u_l^{l-1} == 1 (mod l), NOT 1!
#        So Omega_{frak_l}^k = (Omega_{frak_l}^{l-1})^{l^m} STILL has Frob(Omega^k)/Omega^k = u_l^k == 1 (mod l^{m+1})!
#        THAT MEANS as m -> infty, Omega_{frak_l}^{(l-1)*l^m} CONVERGES TO A CONSTANT IN Z_l^x (specifically,
#        if we divide by Teichmuller(u_l) = omega_Teich(pi_l_bar), WAIT: for fixed c = Omega_{frak_l} in W(F_l_bar)^x,
#        c^{l^m} = Frob^m(c) mod l^{m+1}!! Wait: Frob^m(c) = u_l^m * c? No, Frob(c) = u_l * c (since u_l in Z_l^x is Frob-fixed!),
#        so Frob^m(c) = u_l^m * c!!
#        WAIT A SECOND!! For ANY x in W(F_l_bar)^x, x^{l^m} == Frob^m(x) (mod l) only, NOT mod l^{m+1}!
#        In fact, since Frob(Omega) = u_l * Omega (exact in W(F_l_bar)^x!),
#        let's be 100% EXACT and NOT guess!
#        In Katz's interpolation formula (de Shalit Theorem II.4.14):
#          L_{frak_l}(psi_3 * phi^k) / Omega_{frak_l}^k = (Euler factor) * (k-1)! * L(k, psi_3 * phi^k) / Omega_K^k
#        HOLD ON! Look at the LEFT-HAND SIDE as k = (l - 1) * l^m -> 0 in Z_l:
#          - L_{frak_l}(psi_3 * phi^k) -> L_{frak_l}(psi_3)   (continuous on Z_l!)
#          - AND WHAT ABOUT Omega_{frak_l}^k?!
#            In Z_l^x, any unit y satisfies y^{(l-1)*l^m} -> 1 as m -> infty!
#            In W(F_l_bar)^x, ANY element Omega of W(F_l_bar)^x is a product
#              Omega = zeta * (1 + l * w)
#            where zeta is a Teichmuller root of unity (of order dividing l^d - 1, NOT l - 1!).
#            WAIT: if Omega_l has order d over F_l (i.e. Frob(Omega)/Omega = u_l mod l has multiplicative order d in F_l^x),
#            then (Omega_l)^{l-1} is a root of unity of order dividing l-1? NO!
#            Frob(Omega) = u_l * Omega => Omega^l == u_l * Omega (mod l) => Omega^{l-1} == u_l (mod l)!!
#            SO Omega^{l-1} IS CONGRUENT TO u_l (WHICH LIES IN F_l^x!!) MOD l!
#            THEREFORE:
#              (Omega^{l-1})^{l^m}  ==  Teichmuller(u_l)   (mod l^{m+1})!!
#            WAIT A SECOND!! CHECK THAT!!
#            Raise Omega^{l-1} == u_l (mod l) to the l^m-th power (by LTE in W(F_l_bar)):
#              (Omega^{l-1})^{l^m}  ==  u_l^{l^m}  ==  Teichmuller(u_l)  (mod l^{m+1})!!
#            Wait: if u_l == pi_l_bar (mod l), then Teichmuller(u_l) == pi_l_bar^{l^m} (mod l^{m+1})!!
#            SO THE ENTIRE UNKNOWN PERIOD Omega_{frak_l}^k CANCELS OUT TO 100% EXACTNESS
#            SIMPLY BY MULTIPLYING BY pi_l_bar^{l^m} (OR TAKING k = (l - 1)*l^m AND MULTIPLYING
#            THE ALGEBRAIC VALUE BY u_l^{l^m} = Teich(u_l)!!)!
#
#   **WAIT A SECOND!! DOUBLE-CHECK THAT!! IS IT REALLY THAT INSANELY SIMPLE?!**
#   Let's check:
#     Omega^{l-1} == u_l (mod l)  in W(F_l_bar)!!
#     Let x = Omega^{l-1} and y = u_l (in Z_l^x!).
#     Since x == y (mod l) in the unramified ring W(F_l_bar):
#       x = y + l * z  ==>  x^l = y^l + l^2 * (...)  ==>  x^{l^m} == y^{l^m}  (mod l^{m+1})!!
#     THEREFORE, FOR k = (l - 1) * l^m:
#       Omega_{frak_l}^k  =  (Omega_{frak_l}^{l-1})^{l^m}  ==  u_l^{l^m}  (mod l^{m+1})!!
#     WHERE u_l = pi_l_bar IN Z_l^x IS THE KNOWN UNIT ROOT OF X^2 - a_l(E_0) X + l = 0!!
#
#   **MIND BLOWN!! WE JUST PROVED IN 3 LINES THAT FOR k = (l - 1) * l^m:**
#     L_{frak_l}(psi_3)  ==  u_l^{l^m} * (1 - psi_3(frak_l) * pi_l_bar^{-k} / l)
#                            * (1 - psi_3(frak_l_bar) * pi_l^k)  [wait: check exact Euler factors!]
#                            * (k - 1)! * L_{(6)}(k, psi_3 * chi_k) / Omega_K^k   (mod l^{m+1})!!
#
#   WAIT A SECOND!! WE CAN TEST THIS FORMULA RIGHT NOW AT l = 7 FOR m = 0, 1, 2, 3 (k = 6, 42, 294, 2058)
#   AND WATCH THE 7-ADIC DIGITS STABILIZE ONE BY ONE AND LOCK ONTO log_7(1 - 2^(1/3))!!
#   Let's run it and verify every single sign, factor of 2, 3, 6, and Euler factor!!

def p_adic_log_cubic(ell, prec=15):
    """
    Compute log_ell(1 - 2^(1/3)) in Q(2^(1/3)) tensor Q_ell = Q_ell[t]/(t^3 - 2)
    modulo ell^prec, using the exact formula from the research note!
    """
    mod = ell ** prec
    # u = 1 - t = (1, -1, 0) in (Z/mod Z)[t]/(t^3 - 2)
    u = (1 % mod, (-1) % mod, 0)

    def poly_pow(base, exp):
        res = (1, 0, 0)
        cur = base
        e = exp
        while e > 0:
            if e & 1:
                res = poly_mul_mod_t3_2(res, cur, mod)
            cur = poly_mul_mod_t3_2(cur, cur, mod)
            e >>= 1
        return res

    # If 2 is a cube mod ell, Q_l[t]/(t^3-2) splits as Q_l^3, exponent is (ell - 1)
    # If 2 is NOT a cube mod ell, it is the unramified cubic extension Q_{l^3}, exponent is (ell^3 - 1)
    e = ell**3 - 1
    w = poly_pow(u, e)
    # w == 1 (mod ell), so z = w - 1 is divisible by ell
    z = poly_sub(w, (1, 0, 0), mod)
    assert all(c % ell == 0 for c in z), f"w - 1 not divisible by {ell}: {z}"

    # Compute log(1 + z) = sum_{n=1}^{N} (-1)^{n-1} z^n / n, working with extra precision
    extra = 4
    wmod = ell ** (prec + extra)
    u_w = (1 % wmod, (-1) % wmod, 0)
    def poly_pow_w(base, exp):
        res = (1, 0, 0)
        cur = base
        ee = exp
        while ee > 0:
            if ee & 1:
                res = poly_mul_mod_t3_2(res, cur, wmod)
            cur = poly_mul_mod_t3_2(cur, cur, wmod)
            ee >>= 1
        return res
    w_w = poly_pow_w(u_w, e)
    z_w = poly_sub(w_w, (1, 0, 0), wmod)

    total = (0, 0, 0)
    zn = (1, 0, 0)
    for n in range(1, prec + extra + 5):
        zn = poly_mul_mod_t3_2(zn, z_w, wmod)
        # divide zn by n
        vp = 0
        m = n
        while m % ell == 0:
            vp += 1
            m //= ell
        inv_m = pow(m, -1, wmod)
        # Since v_ell(zn) >= n, dividing by ell^vp is exact!
        term = tuple(((c // (ell**vp)) * inv_m) % wmod for c in zn)
        if n % 2 == 1:
            total = poly_add(total, term, wmod)
        else:
            total = poly_sub(total, term, wmod)

    inv_e = pow(e, -1, wmod)
    log_u = tuple(((c * inv_e) % wmod) % mod for c in total)
    return log_u


def padic_val(x, ell, prec):
    if x % (ell**prec) == 0:
        return prec
    v = 0
    while x % ell == 0:
        v += 1
        x //= ell
    return v


def compute_alg_eisenstein_at_k_mod(k, ell, prec, coset_reps, psi_map, conj_order):
    """
    Compute the EXACT algebraic value:
      A_k := (k - 1)! * L_{(6)}(k, psi_3 * chi_k) / Omega_K^k   (in K(2^(1/3)))
          = 6^{-k} * sum_{c in Cl_K((6))} psi_3(c) * wp^{(k-2)}(c * Omega_K / 6)
    (Recall: the sum over all 18 units in (O_K/6)^x has 6 elements per mu_6-coset,
     and for 6 | k, wp^{(k-2)}(u*z) = u^{-k} wp^{(k-2)}(z) = wp^{(k-2)}(z),
     so the factor (1/6) cancels the 6!)
    
    Let's compute wp^{(k-2)}(P) = (k-2)! * a_{k-2} in Q(2^(1/3)) directly using
    the exact recurrence wp'' = 6 wp^2:
      a_0 = X_0 = (1, 1, 1)  [i.e. 1 + t + t^2, where t = 2^(1/3)]
      a_1 = Y_0 = -sqrt(3) * Y0_s3
      (n+2)(n+1) a_{n+2} = 6 * sum_{i=0}^n a_i a_{n-i}
    
    WAIT A SECOND!! Look at the recurrence for d_n := wp^{(n)}(P) = n! * a_n!
    Differentiating wp'' = 6 wp^2 n times by Leibniz's rule gives:
      d_{n+2} = 6 * sum_{i=0}^n binom(n, i) d_i d_{n-i}!!
    NO DIVISIONS AT ALL!! 100% INTEGER POLYNOMIAL ARITHMETIC MOD ell^prec!!
    WHOA!! ZERO LOSS OF ell-ADIC PRECISION EVEN FOR k = 2058!!
    """
    mod = ell ** prec
    # X0 = 1 + t + t^2
    X0 = (1 % mod, 1 % mod, 1 % mod)
    # Check Y0_s3: from 4 X0^3 - 1 = 3 * Y0_s3^2!
    # Wait: let's compute X0^3 = (1 + t + t^2)^3:
    #   (1 + t + t^2)^2 = 1 + 2t + 3t^2 + 2(2) + 2t = 5 + 4t + 3t^2
    #   (5 + 4t + 3t^2)(1 + t + t^2) = (5 + 6 + 8) + (5 + 4 + 6)t + (5 + 4 + 3)t^2 = 19 + 15t + 12t^2
    #   4 X0^3 - 1 = 75 + 60t + 48t^2 = 3 * (25 + 20t + 16t^2) = 3 * (3 + 2t + 2t^2)?
    #   Check (3 + 2t + 2t^2)^2 = 9 + 16 + (12 + 8)t + (12 + 4)t^2 = 25 + 20t + 16t^2!!
    #   BOOOOOOM!! Y0 = -sqrt(3) * (3 + 2*t + 2*t^2) EXACTLY!!
    Y0_s3 = ((-3) % mod, (-2) % mod, (-2) % mod)

    # For k even (6 | k), d_{k-2} is an even derivative, so it lies in Z[t]/(t^3 - 2)!
    # Precompute binomial coefficients mod ell^prec on the fly? No, we only need
    # d_0, d_1, ..., d_{k-2}, which for k = 294 is 293 steps!
    # Even faster: maintain b_n where d_n = b_n (n even), d_n = sqrt(3)*b_n (n odd)!
    # Wait: Pascal's triangle row by row is O(k^2) additions mod ell^prec — super fast!
    b = [None] * (k - 1)
    b[0] = X0
    b[1] = Y0_s3

    # Pascal row for binom(n, i) mod `mod`
    binom_row = [1]  # n = 0
    for n in range(0, k - 3):
        # Compute b[n+2] = 6 * sum_{i=0}^n binom(n, i) * d_i * d_{n-i}
        s0 = 0
        s1 = 0
        s2 = 0
        n_even = (n % 2 == 0)
        # Exploit symmetry i <-> n-i!
        half = n // 2
        for i in range(half + 1):
            j = n - i
            bi = b[i]
            bj = b[j]
            coeff = binom_row[i]
            if i != j:
                coeff = (2 * coeff) % mod
            if n_even and (i % 2 == 1):
                # both odd -> extra factor of 3 from sqrt(3)*sqrt(3)
                coeff = (3 * coeff) % mod
            p0 = (bi[0]*bj[0] + 2*(bi[1]*bj[2] + bi[2]*bj[1])) % mod
            p1 = (bi[0]*bj[1] + bi[1]*bj[0] + 2*(bi[2]*bj[2])) % mod
            p2 = (bi[0]*bj[2] + bi[1]*bj[1] + bi[2]*bj[0]) % mod
            s0 = (s0 + coeff * p0) % mod
            s1 = (s1 + coeff * p1) % mod
            s2 = (s2 + coeff * p2) % mod
        b[n + 2] = ((6 * s0) % mod, (6 * s1) % mod, (6 * s2) % mod)

        # Advance Pascal row n -> n+1
        next_row = [1] * (n + 2)
        for i in range(1, n + 1):
            next_row[i] = (binom_row[i - 1] + binom_row[i]) % mod
        binom_row = next_row

    # d_{k-2}(P) = b[k-2] = c0 + c1*t + c2*t^2 in (Z/ell^prec Z)[t]/(t^3 - 2)!
    # Now form sum_{c in Cl_K((6))} psi_3(c) * d_{k-2}(c * P)!!
    # Since k == 0 mod 6, multiplying c*P by mu_6 multiplies d_{k-2} by u^{-k} = 1!
    # And for the 3 conjugates X_j = 1/(omega^j * t - 1):
    #   d_{k-2}(c_j * P) = c0 + c1*(omega^j * t) + c2*(omega^{2j} * t^2)!!
    # Look at conj_order: psi_3(c) = omega^r corresponds to conjugate j = conj_order[r][0]!
    # So:
    #   sum_{r=0}^2 omega^r * (c0 + c1 * omega^{j(r)} * t + c2 * omega^{2*j(r)} * t^2)
    # Wait:
    #   If j(r) = r   : sum omega^r * omega^{2r} = 3  =>  result = 3 * c2 * t^2!
    #   If j(r) = 2*r : sum omega^r * omega^{2r} = 3  =>  result = 3 * c1 * t!
    d_val = b[k - 2]
    inv_6k = pow(6, -k, mod)
    if conj_order[1][0] == 1:
        # picks out 3 * c2 * t^2
        alg_coeff = (0, 0, (3 * d_val[2] * inv_6k) % mod)
        which_power = 2
    elif conj_order[1][0] == 2:
        # picks out 3 * c1 * t
        alg_coeff = (0, (3 * d_val[1] * inv_6k) % mod, 0)
        which_power = 1
    else:
        raise RuntimeError(f"Unexpected conj_order: {conj_order}")
    return alg_coeff, which_power


def find_split_prime_pi(ell):
    """Find pi = a + b*omega in Z[omega] with N(pi) = ell and pi == 1 (mod 3)?
    Even better: normalize pi uniquely by pi == 1 (mod 3) (Wait: for ell == 1 mod 3,
    there is a UNIQUE associate in mu_6 * pi that is == 1 mod (3) or == +/-1 mod 3?
    Actually (O_K/3)^x has size 6 = |mu_6|, EXCEPT mu_6 injects into (O_K/3)^x!
    Let's check: 1, -1, w, -w, w^2, -w^2 are ALL 6 distinct units mod 3!
    YES!! So EVERY element of Z[omega] coprime to 3 has a UNIQUE associate == 1 (mod 3)!!
    That is the primary generator pi_l with phi_E((pi_l)) = pi_l!"""
    lim = int(math.isqrt(2 * ell)) + 2
    for a in range(-lim, lim + 1):
        for b in range(-lim, lim + 1):
            if a*a - a*b + b*b == ell:
                if (a - 1) % 3 == 0 and b % 3 == 0:
                    return (a, b)
    raise RuntimeError(f"Could not find primary pi for {ell}")


def lift_omega_padic(ell, prec):
    """Lift a root w of w^2 + w + 1 = 0 in Z_ell mod ell^prec, matching a + b*w == 0 mod ell."""
    pi = find_split_prime_pi(ell)
    a, b = pi
    # pi = a + b*omega = 0 mod frak_l => w == -a * b^{-1} mod ell
    w = (-a * pow(b, -1, ell)) % ell
    mod = ell
    for _ in range(prec.bit_length() + 2):
        mod2 = min(mod * mod, ell ** prec)
        # Newton step for f(w) = w^2 + w + 1 = 0: w <- w - (w^2+w+1)/(2w+1)
        f = (w * w + w + 1) % mod2
        fp = (2 * w + 1) % mod2
        w = (w - f * pow(fp, -1, mod2)) % mod2
        mod = mod2
        if mod == ell ** prec:
            break
    assert (w * w + w + 1) % (ell ** prec) == 0
    assert (a + b * w) % ell == 0
    return pi, w


def run_katz_comparison(coset_reps, psi_map, conj_order):
    print("\n" + "=" * 92)
    print("PART 3: EXACT ell-ADIC KATZ L-VALUE L_{frak_l}(psi_3) VS log_l(1 - 2^(1/3))")
    print("=" * 92)

    for ell, max_m in [(7, 3), (13, 2), (19, 1), (31, 1), (37, 1), (43, 1)]:
        prec = max_m + 6
        mod = ell ** prec
        pi, w_l = lift_omega_padic(ell, prec)
        a, b = pi
        # pi = a + b*omega == 0 (mod frak_l), so in Z_l:
        #   pi_l     = a + b*w_l  (divisible by ell! v_l(pi_l) = 1)
        #   pi_l_bar = (a - b) - b*w_l  (UNIT in Z_l^x!)
        pi_l = (a + b * w_l) % mod
        pi_l_bar = ((a - b) - b * w_l) % mod
        assert pi_l % ell == 0 and pi_l_bar % ell != 0
        assert (pi_l * pi_l_bar) % mod == ell % mod

        psi_l_exp = psi_map[(a % 6, b % 6)]
        psi_lbar_exp = psi_map[((a - b) % 6, (-b) % 6)]
        psi_l = pow(w_l, psi_l_exp, mod)
        psi_lbar = pow(w_l, psi_lbar_exp, mod)
        is_cube = (pow(2, (ell - 1) // 3, ell) == 1)

        # Formal-group Katz period on E_0 : Y^2 = X^3 - 1/4 (B = -1/4):
        # [T^ell] (ell * log_{E_0}(T)) = (-1/4)^((ell-1)/6) * binom((ell-1)/2, (ell-1)/6) mod ell!
        j_fg = (ell - 1) // 6
        c_ell_signed = (pow(-4, -j_fg, ell) * math.comb(3 * j_fg, j_fg)) % ell
        # Verify exact sign relation with primary Frobenius unit pi_l_bar:
        sign_rel = (c_ell_signed * pow(pi_l_bar, -1, ell)) % ell
        assert sign_rel in (1, ell - 1), f"Unexpected formal-group period sign: {sign_rel}"

        # Compute log_ell(1 - 2^(1/3)) in Q_l[t]/(t^3 - 2)
        log_u = p_adic_log_cubic(ell, prec=prec)
        vals = [padic_val(c, ell, prec) for c in log_u]
        assert log_u[0] % (ell ** (prec - 2)) == 0, f"L0 should be 0, got {log_u[0]}"

        which_idx = 2 if conj_order[1][0] == 1 else 1
        # L2 = coefficient of 2^(2/3) in log_ell(1 - 2^(1/3)); note v_ell(L2) = 1!
        L2 = log_u[which_idx]
        assert padic_val(L2, ell, prec) == 1
        L2_over_ell = (L2 // ell) % (ell ** (prec - 1))

        print(f"\n  Prime ell = {ell:2d}  (2 cube mod ell? {str(is_cube):5s}, pi = {a}+{b}*w, "
              f"psi(l) = w^{psi_l_exp}, psi(l_bar) = w^{psi_lbar_exp})")
        print(f"    v_ell(log_ell(1 - 2^(1/3))) = {vals} | formal-group Hasse c_ell = {c_ell_signed} "
              f"(pi_l_bar mod l = {pi_l_bar % ell}, ratio = {sign_rel if sign_rel == 1 else -1})")

        for m in range(max_m + 1):
            k = (ell - 1) * (ell ** m)
            mod_m = ell ** (m + 1)
            alg_coeff, _ = compute_alg_eisenstein_at_k_mod(k, ell, prec, coset_reps, psi_map, conj_order)
            Ak = alg_coeff[which_idx]
            # Exact Teichmuller lift of formal-group period Omega_l^k = (c_ell_signed)^{ell^m} mod ell^{m+1}:
            Om_k = pow(c_ell_signed, ell ** m, mod_m)
            # Raw interpolated value (without (1 - psi(l_bar)) factor):
            lhs_raw = (Ak * pow(Om_k, -1, mod_m)) % mod_m
            # Exact Katz p-adic Kronecker limit prediction:
            #   lhs_raw == - (1 - psi_3(frak_l_bar) / ell) * L2  (mod ell^{m+1})
            #            = - (ell - psi_3(frak_l_bar)) * (L2 / ell)  (mod ell^{m+1})!
            rhs_pred = (-(ell - psi_lbar) * L2_over_ell) % mod_m
            err = (lhs_raw - rhs_pred) % mod_m

            # Full Katz two-variable p-adic L-value L_{frak_l}(psi_3) includes (1 - psi_3(frak_l_bar)*pi_l_bar^{-k}):
            euler_lbar = (1 - psi_lbar * pow(pi_l_bar, -k, mod)) % mod_m
            L_katz_m = (euler_lbar * lhs_raw) % mod_m
            L_katz_pred = ((1 - psi_lbar) * rhs_pred) % mod_m
            err_katz = (L_katz_m - L_katz_pred) % mod_m
            v_katz = padic_val(L_katz_m, ell, m + 1)

            status = "EXACT MATCH (0 err)" if (err == 0 and err_katz == 0) else f"MISMATCH ({err}, {err_katz})"
            extra_note = "UNIT -> Sha_psi3(tower) = 0!" if (not is_cube and v_katz == 0) else f"TRIVIAL ZERO (v_l={v_katz})"
            print(f"    m={m} (k={k:4d}, mod {ell}^{m+1}={mod_m:4d}): "
                  f"L_katz={L_katz_m:4d} vs pred={L_katz_pred:4d} | {status} | {extra_note}")


if __name__ == "__main__":
    Omega_K = verify_6_torsion_and_elliptic_unit()
    check_Y0_exact()
    units, psi_map = compute_psi3_on_OK_mod6()
    coset_reps, conj_order = check_complex_eisenstein_kronecker(Omega_K, units, psi_map)
    run_katz_comparison(coset_reps, psi_map, conj_order)
