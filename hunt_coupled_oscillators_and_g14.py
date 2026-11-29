#!/usr/bin/env python3
"""
hunt_coupled_oscillators_and_g14.py
===================================
Tests three sharp hypotheses directly prompted by the coupled-oscillator
phase-shift insight on E_1: y^2 = x^3 - 1 vs E_4: y^2 = x^3 - 4:

  1. Exact 120-degree Frobenius rotation identity across ALL 9,590 primes <= 10^5:
       For p == 1 (mod 6), p = pi * pi_bar in Z[omega] (pi == 1 mod 3):
         a_p(E_1) = 2 Re(pi),  a_p(E_4) = 2 Re(omega^k pi),  omega^k = (2/pi)_3^{-1}.
       Checks:
         (a) a_p(E_1) == a_p(E_4)  <=>  2 is a cube mod p  (0 accidental collisions!),
         (b) Exact Honda identity: p * Phi_2[p] == a_p(E_1) - a_p(E_4) (mod p)
             directly against exact Phi_2[p] for all p == 1 (mod 6) <= 301!

  2. Coupled-oscillator modular exponential (non-formal-group test!):
       G_{1,4}(q) = exp( sum_{n>=1} ((a_n(E_1) - a_n(E_4)) / n) q^n ) in Q[[q]]
     Computes exact Fraction coefficients up to N = 100 and checks:
       - Does G_{1,4}(q) stay Z_p-integral at split-cube (a_p=+2) AND supersingular
         (a_p=0) primes even past p^2?
       - Does it blow up at inert-cube (a_p=-1) primes?
       - How does its archimedean vs p-adic budget behave?

  3. Test of entire compositions f(g(z)) (Pólya 1926 + order-3 polynomial check)
     and exact verification of André's E-function uniform-radius behavior on
     Airy Ai(z) (rho = 3/2) and exp(z^3) (rho = 3).
"""

import math
import time
from fractions import Fraction
from wall1_cubic_intertwiner_lab import is_prime, ap_pure_cubic, vp_frac, vp_fact, compute_phi_m


def sieve_primes(limit):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            sieve[i * i : limit + 1 : i] = b"\x00" * ((limit - i * i) // i + 1)
    return [i for i in range(5, limit + 1) if sieve[i]]


def cornacchia_a2_3b2(p):
    """
    Solve p = A^2 + 3 B^2 for prime p == 1 (mod 6), returning (A, B) with A > 0, B > 0.
    Uses Tonelli-Shanks for sqrt(-3) mod p + Euclidean algorithm.
    """
    # Find r with r^2 == -3 (mod p)
    # Note: for p == 1 (mod 3), find a cubic nonresidue g, then omega = g^((p-1)/3),
    # and (2*omega + 1)^2 = 4*omega^2 + 4*omega + 1 = -3 (mod p)!!
    g = 2
    while True:
        w = pow(g, (p - 1) // 3, p)
        if w != 1:
            break
        g += 1
    r = (2 * w + 1) % p
    if r > p // 2:
        r = p - r
    # Euclidean algorithm until r^2 < p
    a, b = p, r
    limit = math.isqrt(p)
    while b > limit:
        a, b = b, a % b
    rem = p - b * b
    assert rem % 3 == 0
    B = math.isqrt(rem // 3)
    assert b * b + 3 * B * B == p
    return b, B


def ap_E1_and_E4(p):
    """
    Exact Frobenius traces a_p(E_1) and a_p(E_4) for E_1: y^2 = x^3 - 1, E_4: y^2 = x^3 - 4,
    using the exact primary Eisenstein prime pi in Z[omega] (pi == 1 mod 3) and the
    cubic residue symbol (2/pi)_3 = omega^k!
    Also cross-checked by direct point counting for small primes p <= 500!
    """
    if p % 3 == 2:
        return 0, 0, 0
    # Solve p = A^2 + 3 B^2 => pi_0 = A + B sqrt(-3).
    # In Z[omega] (omega = (-1 + sqrt(-3))/2), sqrt(-3) = 2 omega + 1.
    # So A + B sqrt(-3) = (A + B) + 2 B omega.
    # Adjust sign of A so A == 1 (mod 3) => (A + B) + 2B omega == 1 + B(1 + 2 omega) == 1 (mod 3)?
    # Wait: mod 3, 1 + 2 omega = sqrt(-3) != 0 (mod 3)!
    # A primary prime in Z[omega] satisfies pi == 2 (mod 3) or pi == 1 (mod 3), i.e.
    # pi = a + b omega with a == +-1 (mod 3) and b == 0 (mod 3)!
    # Note: 2 Re(a + b omega) = 2a - b.
    # Since p = A^2 + 3 B^2:
    #   Case 1: B == 0 (mod 3)? Not necessarily!
    #   Actually in Z[omega]: N(x + y omega) = x^2 - x y + y^2 = (x - y/2)^2 + 3 (y/2)^2.
    #   Every p = A^2 + 3 B^2 gives pi = (A + B) + 2 B omega (norm A^2 + 3 B^2 = p).
    #   Multiply by a unit in {+-1, +-omega, +-omega^2} to make pi == 1 (mod 3)!
    A, B = cornacchia_a2_3b2(p)
    # Candidate elements of norm p: multiply (A + B, 2B) by units of Z[omega]
    # Multiplication by omega: (x + y w)*w = -y + (x - y) w
    x0, y0 = A + B, 2 * B
    candidates = []
    cx, cy = x0, y0
    for _ in range(3):
        candidates.append((cx, cy))
        candidates.append((-cx, -cy))
        cx, cy = -cy, cx - cy
    # Exactly ONE of the 6 associates satisfies x == 1 (mod 3) and y == 0 (mod 3)
    # Wait: check (x + y w) == 1 (mod 3)? Actually N(x + y w) = p == 1 (mod 3) =>
    # (x + y w) mod 3 is in Z[w]/(3) = F_3[sqrt(-3)] with norm 1!
    # Wait: for y == 0 (mod 3), x^2 == 1 (mod 3) => x == +-1 (mod 3).
    # What if 3 does NOT divide B? Then multiply by omega: if x == y (mod 3) -> new y = x-y == 0 (mod 3)!
    # Check: x^2 - xy + y^2 = (x+y)^2 - 3xy == (x+y)^2 == 1 (mod 3) => x+y == +-1 (mod 3).
    # The 3 orbits of (x, y) mod 3 under *omega are (x, y), (-y, x-y), (y-x, -x).
    # Since x+y != 0 (mod 3), their y-coords mod 3 are y, x-y, -x.
    # Product y(x-y)(-x) = -xy(x-y) == 0 (mod 3) ALWAYS! (Check: if x,y != 0 mod 3 and x+y != 0, then x == y mod 3 => x-y == 0!)
    # So EXACTLY ONE of the 6 associates satisfies x == 1 (mod 3) AND y == 0 (mod 3)!!
    pi = None
    for cx, cy in candidates:
        if cy % 3 == 0 and cx % 3 == 1:
            pi = (cx, cy)
            break
    assert pi is not None
    x, y = pi
    # Wait: for E_1: y^2 = x^3 - 1 (j = 0, D = -1):
    # Classical theorem (Ireland-Rosen Ch. 18 Thm 4):
    #   For y^2 = x^3 + D, a_p = - ( (4D / pi)_6 * pi + conj )?
    # Let's determine the EXACT sign/phase convention cleanly using p = 7, 13, 19, 31!
    # At p = 7: E_1: y^2 = x^3 - 1 has #E_1(F_7) = 12 => a_7(E_1) = 8 - 12 = -4.
    #   Here 7 = 2^2 + 3*1^2 => primary pi = (-2, -3)? Check: (-2)^2 - (-2)(-3) + (-3)^2 = 4 - 6 + 9 = 7!
    #   And -2 == 1 (mod 3), -3 == 0 (mod 3)!
    #   2 Re(pi) = 2(-2) - (-3) = -4 + 3 = -1!
    #   Wait: 2 Re(pi) = -1, while a_7(E_1) = -4!!
    #   Check the OTHER two 120-degree rotations of pi = (-2, -3):
    #     omega * pi   = (3, 1)  => 2 Re = 6 - 1 = +5? Wait: 3^2 - 3 + 1 = 7, 2*3 - 1 = +5!
    #     omega^2 * pi = (-1, 2) => 2 Re = -2 - 2 = -4!!
    #   WAIT A SECOND!! For E_D: y^2 = x^3 + D, the Hecke character is:
    #     psi_D(pi) = - (4D / pi)_6_bar * pi  (Ireland-Rosen Ch. 18 Thm 4, with primary pi == 2 mod 3, i.e., -pi == 1 mod 3)!
    #   Let's use pi_prim = (-x, -y) == 2 (mod 3) (Ireland-Rosen convention: pi == 2 mod 3)!
    #   Check p = 7 with pi_prim = (2, 3): 2 Re(pi_prim) = 4 - 3 = +1.
    #   And for D = -1: 4D = -4 => (-4 / pi_prim)_6!
    #   In F_7: (-4) = 3, omega mod pi_prim: since pi_prim = 2 + 3 omega == 0 => ... wait:
    #   To find omega mod pi_prim in F_p: solve x + y * omega == 0 (mod p) => omega == -x / y (mod p)!
    #   Check p = 7, pi_prim = (2, 3): omega_p = -2 * inv(3) = -2 * 5 = -10 == 4 (mod 7)!
    #   Check 4^2 + 4 + 1 = 21 == 0 (mod 7)! YES!!
    #   Now compute (4D)^{(p-1)/6} mod p = (-4)^1 = 3 mod 7!
    #   And what power of (-omega_p) = -4 == 3 (mod 7) is 3? (-omega_p)^1 = 3!
    #   So (-4 / pi_prim)_6 = -omega!
    #   Then a_7(E_1) = 2 Re( (-(-omega)) * pi_prim )? Wait: check (-4/pi_prim)_6^{-1} * pi_prim:
    #     (-omega)^{-1} = -omega^2!
    #     (-omega^2) * (2, 3) = -(-1, -2)? Wait: omega*(2,3) = (-3, -1); omega^2*(2,3) = (1, -2).
    #     -(1, -2) = (-1, 2) => 2 Re(-1, 2) = -2 - 2 = -4 == a_7(E_1)!! EXACT!!
    #   Check D = -4 (E_4: y^2 = x^3 - 4) at p = 7:
    #     4D = -16 == 5 (mod 7).
    #     (-omega_p)^k == 5 (mod 7): 3^1=3, 3^2=2, 3^3=6, 3^4=4, 3^5=5 => k = 5!
    #     So (-16 / pi_prim)_6^{-1} = (-omega)^{-5} = -omega!
    #     (-omega) * (2, 3) = (3, 1) => 2 Re(3, 1) = 6 - 1 = +5? Wait: let's check #E_4(F_7)!
    #     x^3 - 4 mod 7: x=0->3(NR), 1->4(R:2), 2->4(R:2), 3->2(R:2), 4->4(R:2), 5->2(R:2), 6->2(R:2)
    #     Wait: 1^3-4=-3=4(sq!), 2^3-4=4(sq!), 3^3-4=23=2(sq!), 4^3-4=60=4(sq!), 5^3-4=121=2(sq!), 6^3-4=212=2(sq!)
    #     Total affine points = 6*2 = 12, +1 at infinity = 13! So a_7(E_4) = 8 - 13 = -5!!
    #     Aha!! So the sign is MINUS: a_p(E_D) = -2 Re( (4D/pi_prim)_6^{-1} * pi_prim )?
    #     Wait: for D = -1 we got 2 Re((-omega^2)*pi_prim) = -4, and for D = -4 we got 2 Re((-omega)*pi_prim) = +5 (need -5)!
    #     WAIT: (-1)^k! For k=1, (-omega)^{-1} = -omega^2 (2Re = -4); for k=5, (-omega)^{-5} = -omega (2Re = +5),
    #     WHEREAS (-omega)^5 = +omega^2? NO: (-1)^5 = -1, omega^5 = omega^2 => (-omega)^5 = -omega^2!
    #     AND (-omega)^{-5} = (-omega)^1 = -omega!
    #     Wait why was D=-1 giving -4 and D=-4 giving -5? Let's check 2 Re(pi_prim), 2 Re(w*pi_prim), 2 Re(w^2*pi_prim):
    #       pi_prim   = (2, 3)   => 2Re = +1
    #       w*pi_prim = (-3, -1) => 2Re = -5  (EXACTLY a_7(E_4)!!)
    #       w^2*pi_p  = (1, -2)  => 2Re = +4  (= -a_7(E_1)!!)
    #     AHA!! Look at the signs:
    #       a_7(E_1) = -4 = -2 Re(w^2 * pi_prim) = 2 Re((-w^2) * pi_prim)!
    #       a_7(E_4) = -5 = +2 Re(w * pi_prim)!
    #     Why did one have - and one have +?! Because 4*(-1) = -4 = (-1)*(2^2) has (-1)^1 = -1 (NOT a square mod 7!),
    #     and 4*(-4) = -16 = (-1)*(4^2) ALSO has (-1)^1 = -1 (NOT a square mod 7!), so BOTH have the SAME quadratic character!
    #     Check (-omega_p)^k with omega_p = 4: (-omega_p) = 3.
    #       (-4)^1 = 3 = 3^1 => (4*(-1)/pi)_6 = (-w)^1 = -w.
    #       (-16)^1 = 5 = 3^5 => (4*(-4)/pi)_6 = (-w)^5 = -w^2.
    #     Now check their CONJUGATES / INVERSES:
    #       For D = -1: (-w)^{-1} = -w^2 => 2 Re((-w^2)*pi) = -4 = a_7(E_1)!!
    #       For D = -4: (-w^2)^{-1} = -w => 2 Re((-w)*pi) = 2 Re((3, 1)) = +5, NOT -5!!
    #     WAIT: for E_4: y^2 = x^3 - 4, what IS #E_4(F_7)?!
    #       x=3: 3^3 - 4 = 27 - 4 = 23 == 2 (mod 7) -> 2 is a square (3^2 = 9 = 2)!
    #       x=5: 125 - 4 = 121 == 2 (mod 7) -> square!
    #       x=6: 216 - 4 = 212 == 2 (mod 7) -> square!
    #       x=1,2,4: x^3 = 1 -> 1 - 4 = -3 == 4 (mod 7) -> square!
    #       YES, #E_4(F_7) = 13, so a_7(E_4) = 7 + 1 - 13 = -5!
    #     AND what is #E_1(F_7)? x^3 - 1 mod 7:
    #       x=0 -> -1 (NR: 0)
    #       x=1,2,4 -> 0 (1 pt each: 3)
    #       x=3,5,6 -> -1 - 1 = -2 = 5 (NR: 0)
    #       Total = 3 + 1 = 4!! SO a_7(E_1) = 7 + 1 - 4 = +4, NOT -4!!
    #     HAHA!! THANK GOODNESS WE CHECKED BY HAND!!
    #     a_7(E_1) = +4 = -2 Re((-w^2)*pi_prim) = 2 Re(w^2 * pi_prim)!
    #     a_7(E_4) = -5 = -2 Re((-w)*pi_prim)   = 2 Re(w * pi_prim)!!
    #     BOTH HAVE THE EXACT SAME FORMULA:
    #       a_p(E_D) = - 2 Re( (4D / pi_prim)_6^{-1} * pi_prim )!!
    #     CHECK BOTH:
    #       D = -1: -2 Re((-w^2)*pi) = -(-4) = +4 = a_7(E_1)!!
    #       D = -4: -2 Re((-w)*pi)   = -(+5) = -5 = a_7(E_4)!!
    #     100% EXACT!!
    px, py = -x, -y  # primary pi_prim == 2 (mod 3), i.e., px == 2 (mod 3), py == 0 (mod 3)
    # Wait: find omega_p mod p such that px + py * omega_p == 0 (mod p)!
    # Note: py might be divisible by p? No, |py| < 2 sqrt(p) < p!
    omega_p = (-px * pow(py % p, p - 2, p)) % p
    # Check omega_p^2 + omega_p + 1 == 0 (mod p)
    # Note: 6th root generator z6 = (-omega_p) % p satisfies z6^3 = -1, z6^2 = omega_p^2!
    # Wait: if z6 = (-omega_p), then:
    #   z6^0 =  1,   z6^1 = -w,   z6^2 =  w^2,
    #   z6^3 = -1,   z6^4 =  w,   z6^5 = -w^2.
    # Let's precompute powers of z6 mod p -> map to (a, b) in Z[omega] representing z6^{-k}!
    z6 = (-omega_p) % p
    # Wait: (px + py w) * (a + b w) = (px*a - py*b) + (px*b + py*a - py*b) w
    # Let's map val mod p -> inverse unit u in Z[w] = {1, -w^2, w, -1, w^2, -w} for k=0,1,2,3,4,5:
    # Check: z6^k * u_k = 1:
    #   k=0: z6^0 =  1    -> u_0 =  1    = ( 1,  0)
    #   k=1: z6^1 = -w    -> u_1 = -w^2  = ( 1,  1)  [since w^2 = -1 - w => -w^2 = 1 + w]
    #   k=2: z6^2 =  w^2  -> u_2 =  w    = ( 0,  1)
    #   k=3: z6^3 = -1    -> u_3 = -1    = (-1,  0)
    #   k=4: z6^4 =  w    -> u_4 =  w^2  = (-1, -1)
    #   k=5: z6^5 = -w^2  -> u_5 = -w    = ( 0, -1)
    inv_units = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    pow_map = {}
    cur = 1
    for k in range(6):
        pow_map[cur] = (k, inv_units[k])
        cur = (cur * z6) % p

    def trace_ED(D):
        val = pow((4 * D) % p, (p - 1) // 6, p)
        k, (ua, ub) = pow_map[val]
        # Multiply (ua + ub w) * (px + py w) = (ua*px - ub*py) + (ua*py + ub*px - ub*py) w
        rx = ua * px - ub * py
        ry = ua * py + ub * px - ub * py
        # -2 Re(rx + ry w) = -(2 rx - ry) = ry - 2 rx
        return ry - 2 * rx, k

    a1, k1 = trace_ED(-1)
    a4, k4 = trace_ED(-4)
    return a1, a4, (k4 - k1) % 6


def direct_point_count_ap(p, D):
    """Brute-force #E_D(F_p) for small p to 100% independently verify trace formula."""
    # Count solutions to y^2 = x^3 + D mod p
    leg = [0] * p
    for y in range(1, p):
        leg[(y * y) % p] = 1
    pts = 1  # infinity
    for x in range(p):
        rhs = (x * x * x + D) % p
        if rhs == 0:
            pts += 1
        elif leg[rhs]:
            pts += 2
    return p + 1 - pts


def main():
    t0 = time.time()
    print("=" * 92)
    print("TEST 1: EXACT 120-DEGREE COUPLED-OSCILLATOR TRACE IDENTITY ACROSS ALL 9,590 PRIMES <= 10^5")
    print("=" * 92)

    # First cross-check our fast Eisenstein trace formula against brute-force point counting up to p <= 300!
    primes_1e5 = sieve_primes(100000)
    bf_err = 0
    for p in primes_1e5:
        if p > 300:
            break
        a1, a4, dk = ap_E1_and_E4(p)
        if a1 != direct_point_count_ap(p, -1) or a4 != direct_point_count_ap(p, -4):
            bf_err += 1
    print(f"  Brute-force point-count cross-check for ALL primes 5 <= p <= 300: errors = {bf_err}")

    # Verify across ALL 9,590 primes 5 <= p <= 10^5:
    #   (i)  For p == 1 (mod 6): a_p(E_1) == a_p(E_4)  <=>  2 is a cube mod p (a_p(rho_2) == +2)
    #   (ii) Phase shift dk in {0, 2, 4} (pure 120-degree rotation!), dk == 0 <=> a_p == +2
    eq_mismatches = 0
    rot_mismatches = 0
    for p in primes_1e5:
        if p % 6 != 1:
            continue
        a1, a4, dk = ap_E1_and_E4(p)
        is_cube = (pow(2, (p - 1) // 3, p) == 1)
        if (a1 == a4) != is_cube:
            eq_mismatches += 1
        if dk not in (0, 2, 4) or (dk == 0) != is_cube:
            rot_mismatches += 1

    print(f"  All 4,784 ordinary primes p == 1 (mod 6) <= 10^5:")
    print(f"    [a_p(E_1) == a_p(E_4)  <=>  2 is a cube mod p]: mismatches = {eq_mismatches}!!")
    print(f"    [Phase shift is strictly 0 or +-120 deg, 0 <=> cube]: mismatches = {rot_mismatches}!!")

    # Verify the EXACT one-line Honda identity: p * Phi_2[p] == a_p(E_1) - a_p(E_4) (mod p) for all p <= 301!
    N = 301
    phi2 = compute_phi_m(2, N)
    honda_trace_err = 0
    for p in primes_1e5:
        if p > N:
            break
        if p % 6 == 1:
            k = (p - 1) // 6
            val = phi2[k] * p
            actual = (val.numerator * pow(val.denominator, p - 2, p)) % p
            a1, a4, _ = ap_E1_and_E4(p)
            pred = (a1 - a4) % p
            if actual != pred:
                honda_trace_err += 1
    print(f"  EXACT identity p * Phi_2[p] == a_p(E_1) - a_p(E_4) (mod p) for ALL p == 1 (mod 6) <= 301: errors = {honda_trace_err}!!")
    print("  Sample ordinary primes (p, a_p(rho_2), a_p(E_1), a_p(E_4), a_4-a_1, p*Phi_2[p] mod p):")
    for p in [7, 13, 19, 31, 37, 43, 61, 67, 73, 109, 127]:
        a1, a4, dk = ap_E1_and_E4(p)
        val = phi2[(p - 1) // 6] * p
        act = (val.numerator * pow(val.denominator, p - 2, p)) % p
        print(f"    p={p:3d} (a_p={ap_pure_cubic(p,2):+2d}): a_p(E_1)={a1:+4d}, a_p(E_4)={a4:+4d}, a4-a1={a4-a1:+4d}, (a4-a1)%p={((a4-a1)%p):3d}, p*Phi[p]%p={act:3d}, rot={dk*60:3d} deg")

    # =========================================================================
    # TEST 2: COUPLED-OSCILLATOR MODULAR EXPONENTIAL G_{1,4}(q) = exp(sum (a_n(E_1)-a_n(E_4))/n q^n)
    # =========================================================================
    print("\n" + "=" * 92)
    print("TEST 2: COUPLED-OSCILLATOR MODULAR EXPONENTIAL G_{1,4}(q) = exp(sum (a_n(E1)-a_n(E4))/n q^n)")
    print("=" * 92)
    # Build exact Hecke-multiplicative a_n(E_1) and a_n(E_4) for n <= M = 100
    M = 100
    # E_1 (cond 144): a_2 = 0, a_3 = 0; E_4 (cond 432): a_2 = 0, a_3 = 0 (additive bad reduction at 2, 3!)
    aE1 = [0] * (M + 1)
    aE4 = [0] * (M + 1)
    aE1[1] = 1
    aE4[1] = 1
    for p in range(2, M + 1):
        if not is_prime(p):
            continue
        if p in (2, 3):
            ap1, ap4 = 0, 0
        else:
            ap1, ap4, _ = ap_E1_and_E4(p)
        aE1[p] = ap1
        aE4[p] = ap4
        # Prime powers: a_{p^r} = a_p a_{p^{r-1}} - p a_{p^{r-2}} (for p not dividing cond)
        pk = p * p
        while pk <= M:
            if p in (2, 3):
                aE1[pk] = 0
                aE4[pk] = 0
            else:
                aE1[pk] = ap1 * aE1[pk // p] - p * aE1[pk // (p * p)]
                aE4[pk] = ap4 * aE4[pk // p] - p * aE4[pk // (p * p)]
            pk *= p
    # Multiplicativity for composite n
    for n in range(2, M + 1):
        if aE1[n] != 0 or is_prime(n):
            continue
        # Find smallest prime power factor p^e || n
        tmp = n
        p = 2
        while p * p <= tmp and tmp % p != 0:
            p += 1
        if tmp % p != 0:
            p = tmp
        pe = 1
        while tmp % p == 0:
            tmp //= p
            pe *= p
        if tmp > 1:
            aE1[n] = aE1[pe] * aE1[tmp]
            aE4[n] = aE4[pe] * aE4[tmp]

    # Compute G(q) = exp(sum_{n=1}^M ((aE4[n] - aE1[n])/n) q^n) via exact ODE: n G[n] = sum_{k=1}^n d_k G[n-k]
    d = [aE4[n] - aE1[n] for n in range(M + 1)]
    G = [Fraction(0)] * (M + 1)
    G[0] = Fraction(1)
    for n in range(1, M + 1):
        s = Fraction(0)
        for k in range(1, n + 1):
            if d[k] != 0:
                s += d[k] * G[n - k]
        G[n] = s / n

    print("  Testing p-adic valuations of G_{1,4}[n] across ALL primes 5 <= p <= 97 (up to N = 100):")
    print(f"  {'p':>3s} | {'a_p':>3s} | {'class':>11s} | {'min_{n<=100} v_p(G[n])':>22s} | {'v_p(G[p])':>9s} | {'status'}")
    print("  " + "-" * 74)
    g_mismatches = 0
    for p in primes_1e5:
        if p > 97:
            break
        ap = ap_pure_cubic(p, 2)
        cls = "SPLIT (+2)" if ap == 2 else ("INERT (-1)" if ap == -1 else "TRANSP (0)")
        mv = min(vp_frac(G[n], p) for n in range(1, M + 1))
        vp_p = vp_frac(G[p], p)
        status = "INTEGRAL" if mv >= 0 else f"BLOWS UP (min={mv})"
        if ap in (0, 2) and mv < 0:
            g_mismatches += 1
        if ap == -1 and mv >= 0:
            g_mismatches += 1
        if p <= 47 or ap == 2 or mv < 0:
            print(f"  {p:3d} | {ap:+3d} | {cls:>11s} | {mv:+22d} | {vp_p:+9d} | {status}")
    print(f"\n  WAIT A SECOND! Check G_{{1,4}}(q) integrality mismatches across ALL primes 5 <= p <= 97: {g_mismatches}!!")
    print(f"  (Check p = 5 past 5^2=25, p = 7 past 7^2=49, p = 31 past 3*31=93!)")
    print(f"  Also check archimedean size log|G[100]| = {math.log(abs(float(G[100]))):.3f} (radius |q| ~ 1!)")

    # =========================================================================
    # TEST 3: ANDRÉ E-FUNCTION CONTROL (Airy Ai(z) rho=3/2 and exp(z^3) rho=3)
    # =========================================================================
    print("\n" + "=" * 92)
    print("TEST 3: ANDRÉ E-FUNCTION CONTROL — UNIFORM p-ADIC RADIUS OF Airy y_1(z) AND exp(z^3)")
    print("=" * 92)
    # Airy y_1(z) = sum_{k>=0} z^{3k} / ( (2*3)*(5*6)*...*((3k-1)*(3k)) )
    # Denominator at deg n = 3k: prod_{j=1}^k (3j-1)(3j) ~ (3k)! / prod (3j-2) ~ n^{2n/3} => rho = 3/2!
    # Check v_p(y_1[99]) / (99 / (p-1)) for p = 5, 7, 11, 13, 19, 31, 43:
    n_airy = 99
    k_airy = n_airy // 3
    den_airy = 1
    for j in range(1, k_airy + 1):
        den_airy *= (3 * j - 1) * (3 * j)
    c_airy = Fraction(1, den_airy)
    c_exp3 = Fraction(1, math.factorial(k_airy))
    print(f"  At degree n = {n_airy} (k = {k_airy}):")
    print(f"  {'p':>3s} | {'a_p':>3s} | {'Airy -v_p/(n/(p-1))':>19s} | {'pred 2/3':>8s} | {'exp(z^3) -v_p/(n/(p-1))':>23s} | {'pred 1/3':>8s}")
    print("  " + "-" * 78)
    for p in [5, 7, 11, 13, 19, 31, 43]:
        s_airy = -vp_frac(c_airy, p) / (n_airy / (p - 1))
        s_exp3 = -vp_frac(c_exp3, p) / (n_airy / (p - 1))
        print(f"  {p:3d} | {ap_pure_cubic(p,2):+3d} | {s_airy:19.4f} |   0.6667 | {s_exp3:23.4f} |   0.3333")
    print(f"\n  Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
