# Base-Clock Spectra, Positivity Criteria, and the Abelian–Non-Abelian Frontier of GRH

> **Preprint & Reproducible Computational Companion** (`November 28, 2026`)
> Full 33-page mathematical preprint: [`base_clock_spectra_grh.pdf`](base_clock_spectra_grh.pdf) ([LaTeX source](base_clock_spectra_grh.tex))

## Overview

Following the November 2026 Lean 4 proof of the Generalized Riemann Hypothesis for **Dirichlet $L$-functions** (Alpöge–Claude; [`lsernau/grh-lean`](https://github.com/lsernau/grh-lean)), Extended / Artin GRH for non-abelian extensions remains open (the sharpest unconditional zero-free half-planes are $\operatorname{Re} s > 31/32$ for Dedekind zeta functions and $\operatorname{Re} s > 7/8$ for unitary Weil/Artin $L$-functions).

This work presents a self-contained analytical, structural, and computational audit of `lsernau/grh-lean` against the first non-abelian frontiers, organized around a **base-2 repeating-decimal digit-clock ladder** for the Kummer fields $L_p = \mathbb{Q}(\zeta_p, 2^{1/p})$:
- **$p = 2$** ($\chi_8$): **Proved** (Dirichlet GRH).
- **Tier 1 (Totally real solvable non-abelian targets)**: $H_{148}^+$ ($\operatorname{Gal} \cong S_3$, disc $+148$) and $H_{D_4}^+$ ($\operatorname{Gal} \cong D_4$ over $\mathbb{Q}(\sqrt{5})$), carrying even $GL_2$ Artin Maass cusp forms — **ready for Lean 4 formalization** via a concrete two-module replacement blueprint.
- **Tier 2 ($p = 3$ first open Kummer target)**: $L_3 = \mathbb{Q}(\zeta_3, 2^{1/3})$ and the weight-1 modular cusp form $L(s, \eta(6z)\eta(18z)) = L(s, \psi_3 / \mathbb{Q}(\sqrt{-3}))$ — blocked by a sharp **Algebraic–Analytic–Arakelov Trilemma**.

---

## Main Results in the Preprint

| Result | Summary | Verified by |
|---|---|---|
| **Props. 2.3 & 2.5** | Zero-slack sharpness of Weil positivity & antisymmetric dipole phase detector | `multibase_dipole_lab.py` |
| **Prop. 6.4** | Route-B Landau half-plane reduction transfers cleanly to $\zeta_{\mathbb{Q}(2^{1/3})}(s) = \zeta(s)L(s,\eta(6z)\eta(18z))$ with exact pole cancellation and zero ramified error | `one_sided_lab.py` |
| **Prop. 7.1** | Exact $B[2]\times B[3]$ interlocking digit-clock reconstruction (`1.17e-14`) & single-prime floor breaks | `multibase_dipole_lab.py` |
| **Thm. 6.1 & Cor. 6.2** | **Wall 1 (CM-Field Obstruction):** classical central-conjugation criterion ($c \in Z(\operatorname{Gal}(L/\mathbb{Q}))$) applied to `CMType E` in `grh-lean`, excluding $L_p$ ($p\ge 3$) and all anticyclotomic Hecke characters of order $\ge 3$ | `cm_wall_p3_audit.py` |
| **Thms. 8.1–8.2 & Props. 8.4, 8.6** | **Complete Tier-1 Blueprint:** `TrianglePrimes`, `StickelbergerSystems`, `LValueSystems`, `GlobalSieve`, `AttachedRepresentations`, and `PrimeSums` transfer to totally real non-abelian $H^+$; `OddSha` reduces to Wiles (1990) + Deligne–Ribet (1980) (verified: $w_2(H_{148}^+)\zeta_{H_{148}^+}(-1) = 320$), and `QuadraticTwist` transfers via Heath-Brown's (1995) $GL_2$ quadratic large sieve (`MeanSq/Diag ∈ [0.72, 1.28]`) | `totally_real_bypass_lab.py`, `frontier_threads_lab.py`, `cyclotomic_bypass_and_tier1_lab.py` |
| **Thms. 8.3 & 8.5** | **Triple-Locked CM Wall** on $p=3$ (axioms G1–G7) and **Positivity–Trace Dichotomy** for bilinear theta products ($+\frac{1}{2}a\log a$ meromorphic Cauchy loss) | `cm_wall_p3_audit.py`, `frontier_threads_lab.py` |
| **Thm. 8.7** | **Cyclotomic $\zeta_q$-Bypass ($q \ge 5$):** entire order-2 product $F_5(X)$ over abelian CM $\mathbb{Q}(\sqrt{-d},\zeta_5)$ shatters Locks 2 & 3 $p$-adically (`0/36` mismatches in $\mathbb{F}_{43}$) and eliminates the $+\frac{1}{2}a\log a$ loss down to linear `0.45815 a` | `cyclotomic_bypass_and_tier1_lab.py` |
| **Thms. 8.8 & 8.9** | **Universal Compact-Group Torus Obstruction & $E_8$ Real-Form Split:** no compact reductive group $G/\mathbb{Q}$ ($S^3, SU(3), U(6), \operatorname{Spin}(8)$, compact $E_{8(-248)}$) can host $L_3$ with $\rho(c)=-I$, while compact $E_{8(-248)}$ hosts Tier-1 $H_{148}^+(\sqrt{-d})$ | `cyclotomic_bypass_and_tier1_lab.py`, `hyperbolic_unit_phs_lab.py` |
| **Prop. 8.10** | **PHS $A_{p-1}$-Block Decomposition & `TwistedLattice.conjAut` Compatibility:** $H_{\mathrm{PHS}}(L_p) = \bigoplus_{k=0}^{p-1} p \cdot 2^{2k/p}(pI_{p-1}-J_{p-1})$, $\det = 2^{(p-1)^2}p^{p(2p-3)}$ (verified to $10^{-13}$–$10^{-16}$ for $p=3,5,7$), and `TwistedLattice.lean` passes on $L_3$ (`ratio = 0.4422 < 1`) | `hyperbolic_unit_phs_lab.py` |
| **Thm. 8.11 & Cor. 8.12** | **Hyperbolic Unit Collapse & Trilemma:** explicit witness unit $v = u_2/u_3 \in U(1)_{L_3/K_3}(\mathcal{O}_{K_3})$ splits into non-torsion Hopf $S^1$ ($|\tau_0(v)|=1$) and hyperbolic ray $\mathbb{R}^\times$ ($|\tau_2(v)| = u_1^{3/2} \approx 7.546$), equalizing algebraic weights across all places and yielding the **Algebraic–Analytic–Arakelov Trilemma** for $p=3$ | `hyperbolic_unit_phs_lab.py` |
| **Prop. 8.13** | **Exhaustive 803-File Audit & Prime-Discriminant Target $H_{229}^+$:** zero hidden Wall 3 across all 803 files (477,124 lines) of `lsernau/grh-lean`; $H_{229}^+$ ($x^3-4x-1$, disc $+229$ prime, $\gcd(229,18480)=1$, Hilbert class field of $\mathbb{Q}(\sqrt{229})$) gives $\delta_{E_s}=\sqrt{229}\,\delta_{K(\zeta_{q_1})}$, $\{2,3\}$-smooth Klingen–Siegel integer $w_2\zeta_{H_{229}^+}(-1)=20{,}736$, Heath-Brown `MeanSq/Diag ∈ [0.396, 0.541]`, and isolates the single $\psi_{229}$ Shapiro summand in `OddSha` | `audit_grh_lean_803.py`, `hardened_artin_clocks_lab.py` |
| **Prop. 8.14** | **Cluster-D Finite-Level Architecture for $H_{229}^+$:** 3-line No-Go Lemma (no non-abelian CM field is abelian over an imaginary quadratic base); exact 29-cone Shintani rational values ($L(-1,\rho_{229})=8$, $L(-3,\rho_{229})=10{,}664$, $L(-5,\rho_{229})=144{,}824{,}168$, `0` exact error); finite-level odd-prime Dasgupta–Kakde ($e=0$) + Shintani–Kummer descent eliminating Iwasawa theory, Hida families, and $p=2$ | `cluster_d_shintani_h229.py` |

---

## Reproducible Python Laboratories

Install dependencies:

```bash
pip install -r requirements.txt
```

Run any (or all) of the eight self-contained verification laboratories:

| Script | Output Figure | What It Verifies |
|---|---|---|
| `python3 verify_clock_zeros.py` | `clock_recovery_verification.png` | 9,590-prime modular match vs. $\eta(6z)\eta(18z)$ (0 mismatches) & 12/12 zero recovery |
| `python3 one_sided_lab.py` | `one_sided_ceiling_lab.png` | Exact `primeRemainder` ceiling, Davenport–Heilbronn failure, Route-B $\zeta_{\mathbb{Q}(2^{1/3})}$ cancellation |
| `python3 multibase_dipole_lab.py` | `multibase_interlocking_clocks.png` | 13-digit Weil explicit formula (`2.77e-13`), dipole detection, single-prime floor breaks, $B[2]\times B[3]$ clocks (`1.17e-14`) |
| `python3 totally_real_bypass_lab.py` | `totally_real_bypass_lab.png` | Tier-1 $H_{148}^+$ ($S_3$) and $H_{D_4}^+$ ($D_4$) bounded remainders, even Maass spectra, Layer-2 verification |
| `python3 cm_wall_p3_audit.py` | *(console audit)* | Exhaustive $S_3$ / $C_2: y^2 = x^3 + 4$ verification of the Triple-Locked CM Wall |
| `python3 frontier_threads_lab.py` | *(console audit)* | Klingen–Siegel $w_2(H_{148}^+)\zeta_{H_{148}^+}(-1)=320$ & bilinear Positivity–Trace audit mod `43` |
| `python3 cyclotomic_bypass_and_tier1_lab.py` | `cyclotomic_bypass_and_tier1.png` | Heath-Brown $GL_2$ quadratic large sieve (`MeanSq/Diag ∈ [0.72, 1.28]`), entire $F_5(X)$ mod `43`, non-diagonal $Q_5^{(z)}$ |
| `python3 hyperbolic_unit_phs_lab.py` | `hyperbolic_unit_phs_e8.png` | Witness unit $v = u_2/u_3$, $A_2$ hexagonal unit lattice (`4.44e-16`), $H_{\mathrm{PHS}}(L_p)$ ($p=3,5,7$), $E_8$ split, `TwistedLattice.conjAut` |
| `python3 hardened_artin_clocks_lab.py` | `hardened_artin_clocks.png` | $X = 10^8$ clock hardening (`22/22` zeros), 6-field $S_3$ benchmark, $H_{229}^+$ (`w_2 ζ(-1) = 20,736`, HB `[0.396, 0.541]`), Route-B injected zeros, $p=5,7$ clocks |
| `python3 audit_grh_lean_803.py <path>` | *(console audit)* | Exhaustive 803-file (477,124-line) static dependency audit of `lsernau/grh-lean` (`grh/src/`) confirming zero Wall 3 |
| `python3 cluster_d_shintani_h229.py` | *(console audit)* | No-Go Lemma (CM over imag. quad.), exact 29-cone Shintani `Fraction` values ($L(-1,-3,-5,\rho_{229})$ = `8`, `10664`, `144824168`), Cluster-D descent |
| `python3 independent_checks_1e9_lab.py` | `independent_checks_1e9.png` | Independent 15-digit $q$-series zero audit (23 zeros in $[0,26]$), multithreaded C99 push to $X=10^9$ (`50,847,534` primes, `clock_sieve_1e9.c`), residual decay (`0.00057` on $n\le 10$ with $p^k$), and totally real $S_3$ ($H_{229}^+$) & $D_4$ ($H_{D_4}^+$) Route-B ceilings to $x=2\times 10^7$ |

### Compiling the Preprint

```bash
pdflatex base_clock_spectra_grh.tex
pdflatex base_clock_spectra_grh.tex
```

The manuscript compiles with **0 warnings, 0 overfulls, 0 underfulls, and 0 errors** (33 pages).

---

## Visual Highlights

### Hardened $X = 10^8$ Base-2 Clock, 6-Field $S_3$ Benchmark, $H_{229}^+$, & Route-B Off-Line Zero Injection
![Hardened Artin clocks and H_229+ benchmark](hardened_artin_clocks.png)

### Cyclotomic $\zeta_q$-Bypass & Tier-1 $GL_2$ Large-Sieve Closure
![Cyclotomic bypass and Tier-1 closure](cyclotomic_bypass_and_tier1.png)

### Hyperbolic Unit Collapse, $A_2$ Unit Lattice, and PHS $A_2$-Block Decomposition
![Hyperbolic unit collapse and PHS decomposition](hyperbolic_unit_phs_e8.png)
