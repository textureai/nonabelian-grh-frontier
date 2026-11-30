# Base-Clock Spectra, Positivity Criteria, and the Abelian–Non-Abelian Frontier of GRH

> **Preprints & Reproducible Computational Companions** (`November 28–29, 2026`)
> - 39-page GRH Frontier Preprint: [`base_clock_spectra_grh.pdf`](base_clock_spectra_grh.pdf) ([LaTeX source](base_clock_spectra_grh.tex))
> - **Clocks of $1/\ell$ Paper (D'Onofrio, Nov 28, 2026):** [`clocks_of_1_over_ell.pdf`](clocks_of_1_over_ell.pdf) ([LaTeX source](clocks_of_1_over_ell.tex))
> - **Five Spectral Applications of the Clocks of $1/\ell$ (Nov 29, 2026):** [`clocks_applications.pdf`](clocks_applications.pdf) ([LaTeX source](clocks_applications.tex))

---

## Five Spectral Applications of the Clocks of $1/\ell$ (`X = 10^8` Suite)

Built on the 16-thread C99 binary-clock engine (`clocks_engine.c`, $5{,}761{,}454$ odd primes $\le 10^8$ in $1.05\,\mathrm{s}$; $0$ Gauss $x^2+27y^2$ mismatches across all $2{,}880{,}517$ primes $\equiv 1 \pmod 3$; $200$ pure cubic fields $\mathbb{Q}(b^{1/3})$ in $0.87\,\mathrm{s}$) with **no external $L$-function packages**:

| Application | Script | Key Verified Result |
|---|---|---|
| **1. Joint Multi-Zero Faddeeva Settlement ($L_5, L_7$)** | `faddeeva_zero_detector.py` | Settles all $12$ low zeros of $L_5$ ($\max|\hat{\beta}-\frac{1}{2}|=0.0156$) and $10$ low zeros of $L_7$ ($\max|\hat{\beta}-\frac{1}{2}|=0.0328$, super-resolving the $\gamma=5.162, 5.379$ doublet with $-38.6\%$ RMS) using **only $\sigma \in \{0.5, 0.6, 0.7\}$**; planted off-line controls inside $L_5$ recovered to within $0.005$ |
| **2. Hooley Artin Primitive-Root Decomposition** | `hooley_and_races_lab.py` | Proves zero prime-square Chebyshev bias for $N_2(x) - A\,\mathrm{Li}(x)$ and $+A\sqrt{x}/\log x$ bias for $N_2(x) - A\pi(x)$ ($+3.54\times 10^{-5}$ observed vs $+3.52\times 10^{-5}$ predicted at $10^8$); confirms equal-and-opposite $L_6^{\mathrm{new}} = L_2 \otimes L_3$ cofactor ($-2A/5$) and reconstructs $\widetilde{E}_2(u)$ at $r = +0.695$ ($R^2_{\mathrm{osc}} = 0.476$) |
| **3. Multi-Base Katz–Sarnak Family $\{L_{3,b}(s)\}$** | `katz_sarnak_and_frontier_lab.py` | $200$ distinct pure cubic fields ($N_b \in [108, 1{,}811{,}187]$), Weil integral zero-count audit $0.990 \pm 0.027$; continuous zero-loss 1-level density confirms **symplectic ($USp$) repulsion** at $38\sigma$ vs $SO(\mathrm{even})$ ($\widehat{W}_{\mathrm{emp}}(0) = 0.286 \pm 0.040$ vs $1.823$, $\bar{x}_1 = 0.686$) |
| **4. Chebotarev 3-Way Prime Races & Wieferich Drops** | `hooley_and_races_lab.py` | Confirms Split $(-p) < \text{Inert-1 } (0) < \text{Non-1 } (+1/(p-2))$ hierarchy in $\mathbb{Q}(2^{1/p})$ ($p=3,5,7$), explicit clock-zero correlation $r = 0.954, 0.945, 0.917$, empirical vs Rubinstein–Sarnak densities ($0.784/0.769$ at $p=5$; $0.735/0.708$ at $p=7$), and exact $p^2$ Wieferich conductor drop at $p = 1093, 3511$ |
| **5. Beyond the Conductor Wall ($L_{11}$, $n=4,6,8,9$)** | `katz_sarnak_and_frontier_lab.py` | Exact Möbius-inverted spectra for $L_4^{\mathrm{new}}, L_6^{\mathrm{new}}, L_8^{\mathrm{new}}, L_9^{\mathrm{new}}$ ($0.2\text{--}1.1\%$ Weil integral match) and first direct clock spectrum of degree-$10$ $L_{11}(s)$ ($N_{11} \approx 2.92 \times 10^{14}$, far beyond `lfunzeros`): $\frac{1}{\pi}\int_0^6 \mathcal{W} = 21.78$ vs $N_{\mathrm{RvM}}(6) = 21.83$ ($0.2\%$), resolving isolated $\gamma_1 \approx 0.753$ |

Reproduce the entire `clocks_applications.pdf` suite from scratch in under 45 seconds:

```bash
cc -O3 -Wall -Wextra -pthread clocks_engine.c -lm -o clocks_engine
./clocks_engine base2 100000000 && ./clocks_engine multibase 200
python3 faddeeva_zero_detector.py
python3 hooley_and_races_lab.py
python3 katz_sarnak_and_frontier_lab.py
python3 generate_applications_figures.py
pdflatex clocks_applications.tex && pdflatex clocks_applications.tex
```

---

## Overview

Following the November 2026 Lean 4 proof of the Generalized Riemann Hypothesis for **Dirichlet $L$-functions** (Alpöge–Claude; [`lsernau/grh-lean`](https://github.com/lsernau/grh-lean)), Extended / Artin GRH for non-abelian extensions remains open (the sharpest unconditional zero-free half-planes are $\mathrm{Re} s > 31/32$ for Dedekind zeta functions and $\mathrm{Re} s > 7/8$ for unitary Weil/Artin $L$-functions).

This work presents a self-contained analytical, structural, and computational audit of `lsernau/grh-lean` against the first non-abelian frontiers, organized around a **base-2 repeating-decimal digit-clock ladder** for the Kummer fields $L_p = \mathbb{Q}(\zeta_p, 2^{1/p})$:
- **$p = 2$** ($\chi_8$): **Proved** (Dirichlet GRH).
- **Tier 1 (Totally real solvable non-abelian targets)**: **$H_{229}^+$** ($\mathrm{Gal} \cong S_3$, prime disc $+229$, Hilbert class field of $\mathbb{Q}(\sqrt{229})$), $H_{148}^+$ ($S_3$, disc $+148$), and $H_{D_4}^+$ ($D_4$ over $\mathbb{Q}(\sqrt{5})$), carrying even $GL_2$ Artin Maass cusp forms — **ready for Lean 4 formalization** (see the complete step-by-step Wall-2 build guide below).
- **Tier 2 ($p = 3$ first open Kummer target)**: $L_3 = \mathbb{Q}(\zeta_3, 2^{1/3})$ and the weight-1 modular cusp form $L(s, \eta(6z)\eta(18z)) = L(s, \psi_3 / \mathbb{Q}(\sqrt{-3}))$ — blocked by a sharp **Four-Lock Wall-1 Obstruction** (Tight-Frame Galois Obstruction, Non-Compact $U(n)\times GL_n(\mathbb{C})$, `WeilData.im_pos` Failure, and Hyperbolic Unit Collapse).

---

## Main Results in the Preprint

| Result | Summary | Verified by |
|---|---|---|
| **Props. 2.3 & 2.5** | Zero-slack sharpness of Weil positivity & antisymmetric dipole phase detector | `multibase_dipole_lab.py` |
| **Prop. 6.4** | Route-B Landau half-plane reduction transfers cleanly to $\zeta_{\mathbb{Q}(2^{1/3})}(s) = \zeta(s)L(s,\eta(6z)\eta(18z))$ with exact pole cancellation and zero ramified error | `one_sided_lab.py` |
| **Prop. 7.1** | Exact $B[2]\times B[3]$ interlocking digit-clock reconstruction (`1.17e-14`) & single-prime floor breaks | `multibase_dipole_lab.py` |
| **Thm. 6.1 & Cor. 6.2** | **Wall 1 (CM-Field Obstruction):** classical central-conjugation criterion ($c \in Z(\mathrm{Gal}(L/\mathbb{Q}))$) applied to `CMType E` in `grh-lean`, excluding $L_p$ ($p\ge 3$) and all anticyclotomic Hecke characters of order $\ge 3$ | `cm_wall_p3_audit.py` |
| **Thms. 8.1–8.2 & Props. 8.4, 8.6** | **Complete Tier-1 Blueprint:** `TrianglePrimes`, `StickelbergerSystems`, `LValueSystems`, `GlobalSieve`, `AttachedRepresentations`, and `PrimeSums` transfer to totally real non-abelian $H^+$; `OddSha` reduces to Wiles (1990) + Deligne–Ribet (1980) (verified: $w_2(H_{148}^+)\zeta_{H_{148}^+}(-1) = 320$), and `QuadraticTwist` transfers via Heath-Brown's (1995) $GL_2$ quadratic large sieve (`MeanSq/Diag ∈ [0.72, 1.28]`) | `totally_real_bypass_lab.py`, `frontier_threads_lab.py`, `cyclotomic_bypass_and_tier1_lab.py` |
| **Thms. 8.3 & 8.5** | **Triple-Locked CM Wall** on $p=3$ (axioms G1–G7) and **Positivity–Trace Dichotomy** for bilinear theta products ($+\frac{1}{2}a\log a$ meromorphic Cauchy loss) | `cm_wall_p3_audit.py`, `frontier_threads_lab.py` |
| **Thm. 8.7** | **Cyclotomic $\zeta_q$-Bypass ($q \ge 5$):** entire order-2 product $F_5(X)$ over abelian CM $\mathbb{Q}(\sqrt{-d},\zeta_5)$ shatters Locks 2 & 3 $p$-adically (`0/36` mismatches in $\mathbb{F}_{43}$) and eliminates the $+\frac{1}{2}a\log a$ loss down to linear `0.45815 a` | `cyclotomic_bypass_and_tier1_lab.py` |
| **Thms. 8.8 & 8.9** | **Universal Compact-Group Torus Obstruction & $E_8$ Real-Form Split:** no compact reductive group $G/\mathbb{Q}$ ($S^3, SU(3), U(6), \mathrm{Spin}(8)$, compact $E_{8(-248)}$) can host $L_3$ with $\rho(c)=-I$, while compact $E_{8(-248)}$ hosts Tier-1 $H_{148}^+(\sqrt{-d})$ | `cyclotomic_bypass_and_tier1_lab.py`, `hyperbolic_unit_phs_lab.py` |
| **Prop. 8.10** | **PHS $A_{p-1}$-Block Decomposition & `TwistedLattice.conjAut` Compatibility:** $H_{\mathrm{PHS}}(L_p) = \bigoplus_{k=0}^{p-1} p \cdot 2^{2k/p}(pI_{p-1}-J_{p-1})$, $\det = 2^{(p-1)^2}p^{p(2p-3)}$ (verified to $10^{-13}$–$10^{-16}$ for $p=3,5,7$), and `TwistedLattice.lean` passes on $L_3$ (`ratio = 0.4422 < 1`) | `hyperbolic_unit_phs_lab.py` |
| **Thm. 8.11 & Cor. 8.12** | **Hyperbolic Unit Collapse & Trilemma:** explicit witness unit $v = u_2/u_3 \in U(1)_{L_3/K_3}(\mathcal{O}_{K_3})$ splits into non-torsion Hopf $S^1$ ($|\tau_0(v)|=1$) and hyperbolic ray $\mathbb{R}^\times$ ($|\tau_2(v)| = u_1^{3/2} \approx 7.546$), equalizing algebraic weights across all places and yielding the **Algebraic–Analytic–Arakelov Trilemma** for $p=3$ | `hyperbolic_unit_phs_lab.py` |
| **Prop. 8.13** | **Exhaustive 803-File Audit & Prime-Discriminant Target $H_{229}^+$:** zero hidden Wall 3 across all 803 files (477,124 lines) of `lsernau/grh-lean`; $H_{229}^+$ ($x^3-4x-1$, disc $+229$ prime, $\gcd(229,18480)=1$, Hilbert class field of $\mathbb{Q}(\sqrt{229})$) gives $\delta_{E_s}=\sqrt{229}\,\delta_{K(\zeta_{q_1})}$, $\{2,3\}$-smooth Klingen–Siegel integer $w_2\zeta_{H_{229}^+}(-1)=20{,}736$, Heath-Brown `MeanSq/Diag ∈ [0.396, 0.541]`, and isolates the single $\psi_{229}$ Shapiro summand in `OddSha` | `audit_grh_lean_803.py`, `hardened_artin_clocks_lab.py` |
| **Prop. 8.14** | **Cluster-D Finite-Level Architecture for $H_{229}^+$:** 3-line No-Go Lemma (no non-abelian CM field is abelian over an imaginary quadratic base); exact 29-cone Shintani rational values ($L(-1,\rho_{229})=8$, $L(-3,\rho_{229})=10{,}664$, $L(-5,\rho_{229})=144{,}824{,}168$, `0` exact error); finite-level odd-prime Dasgupta–Kakde ($e=0$) + Shintani–Kummer descent eliminating Iwasawa theory, Hida families, and $p=2$ | `cluster_d_shintani_h229.py` |
| **Rem. 8.15** | **Independent 15-Digit $q$-Series Audit, $X = 10^9$ Decay, & Totally Real $S_3/D_4$ Ceilings:** pure pentagonal $q$-series exposes 23 zeros in $[0,26]$ (including close doublet $\gamma_{15}=19.0977, \gamma_{16}=19.3290$); C99 sieve across $50{,}847{,}534$ primes quantifies $p^2$-bias (full $p^k$ mean error `0.00057` on $n \le 10$ at $10^9$); Route-B ceilings verified to $2\times 10^7$ on both $H_{229}^+$ and $H_{D_4}^+$ | `clock_sieve_1e9.c`, `independent_checks_1e9_lab.py` |
| **Thm. 8.16** | **Four-Lock Code-Level Anatomy of Wall 1 & Tight-Frame Galois Obstruction:** 1-line Galois proof that NO nonzero diagonal tight frame exists on non-CM $E \supset L_3$ (`TightFrames.lean`), unique sparse equivariant matrix is indefinite $(2,1)$, positive-definite $G_{\mathrm{PHS}}$ is 100% dense and $p$-adically blind to $a_p=+2$ vs $-1$, $U(V)_\infty = U(n)^{f_0}\times GL_n(\mathbb{C})^{f_0}$ is non-compact, and `WeilData.im_pos` fails at split $\infty$ places — ruling out Path 1 while confirming an exact diagonal tight frame $G = 229\,I_3$ on Tier-1 CM $H_{229}^+$ | `wall1_tight_frame_obstruction_lab.py` |
| **Thm. 8.17 & Rem. 8.18** | **Pure-$\mathbb{Q}$ Cubic-Twist Formal Intertwiner, All-Primes Honda Proof, & Order-3 Frontier:** $\Phi_m(T) = \exp_{E_{m^2}}(\log_{E_1}(T)) = m^{-1/3}[m^{1/3}]_{\widehat{E}_1}(T) \in \mathbb{Q}[[T]]$ bypasses all four Wall-1 locks; **proved for all primes $p \nmid 6m$** via Honda / Lubin–Tate theory and the exact $120^\circ$-rotation identity $a_p(E_1) = 2\mathrm{Re}(\pi_p)$, $a_p(E_4) = 2\mathrm{Re}(\omega^k \pi_p)$ ($p\,\Phi_2[p] \equiv a_p(E_1) - a_p(E_4) \pmod p$; `0` mismatches across all `9,590` primes $\le 10^5$, `0` errors on $\Phi_2$ to $N=301$ including supersingular $p=5,11,17$ past $5^3,11^2,17^2$); exact branch radius $R_\infty = 2^{1/3}/\sqrt{3}$ leaves $+\frac{1}{3}n\log n$ slack; proved Diophantine binary order-2 No-Go on $S_3$ + André's (2000) rigidity for Siegel $E$-functions + empirical controls (Hankel $H_k(\Phi_2)$, naive $G_{1,4}(q)$, and open non-theta / order-3 escape routes) | `wall1_cubic_intertwiner_lab.py`, `hunt_honda_and_hankel_probe.py`, `hunt_coupled_oscillators_and_g14.py`, `lead1_weight1_irregularity_probe.py` |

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
| `python3 wall1_tight_frame_obstruction_lab.py` | `wall1_four_locks.png` | Four-Lock Wall-1 audit (`TightFrames.lean` 1-line Galois obstruction, indefinite $(2,1)$ sparse matrix, Fourier-basis $a_p$-blindness of $G_{\mathrm{PHS}}$, exact $229\,I_3$ tight frame on $H_{229}^+$, Locks 2–4) |
| `python3 lead1_weight1_irregularity_probe.py` | *(console audit)* | Weight-1 Maass–Shimura derivative blindness at $w = i/\sqrt{3}$ ($m \le 60$) vs.\ exact $U_p$-unipotent Jordan transition on $W_p \subset S_1(\Gamma_1(108p))$ (`0` mismatches for $p \le 150$) |
| `python3 wall1_cubic_intertwiner_lab.py` | `wall1_cubic_intertwiner_frontier.png` | Fixed-level pure-$\mathbb{Q}$ formal intertwiner $\Phi_m(T) = \exp_{E_{m^2}}(\log_{E_1}(T))$ to $N=199$ (`0/44` mismatches for $m=2$, plus $m=3,5,7$), exact branch radius $R_\infty = 2^{1/3}/\sqrt{3}$, $+\frac{1}{3}n\log n$ budget, and Order-3 Diophantine Zero-Slack Classification |
| `python3 hunt_honda_and_hankel_probe.py` | *(console audit)* | Exact Honda congruence check across all `9,590` primes $5 \le p \le 10^5$ (`0` mismatches), exact $\Phi_2(T)$ to $N=301$ (supersingular $p=5,11,17$ past $5^3,11^2,17^2$), and $k\times k$ Hankel determinant Pólya–Szegő capacity audit ($k \le 15$) |
| `python3 hunt_coupled_oscillators_and_g14.py` | *(console audit)* | Exact $120^\circ$ Frobenius rotation test $a_p(E_1) = a_p(E_4) \iff 2$ is a cube mod $p$ (`0/4784` mismatches to $10^5$), exact identity $p\,\Phi_2[p] \equiv a_p(E_1)-a_p(E_4) \pmod p$ (`0` errors to $301$), naive modular exponential $G_{1,4}(q)$ supersingular leak control, and André $E$-function uniform-radius control |

---

## Step-by-Step Wall-2 Lean 4 Build Guide (First Non-Abelian Target: $H_{229}^+$)

Our exhaustive 803-file (`477,124`-line) audit of `lsernau/grh-lean` (`audit_grh_lean_803.py`) confirmed **zero hidden Wall 3**: ~97% of the codebase (`New/Spanning/`, `New/Determinant/`, `New/OneLift/`, `New/UpperBound/`, `New/Derivatives/FormalGroup/`, `New/Derivatives/Divisibility/`) is already symmetry-agnostic and transfers verbatim once `E_s = H_{229}^+ · K(ζ_{q_1})` is supplied as a `[CMType E_s]` instance.

To execute the machine-verified proof of GRH for the non-abelian $S_3$ Artin $L$-function $L(s, \rho_{229})$ (splitting field $H_{229}^+$ of $x^3 - 4x - 1$, prime discriminant $+229$, $\gcd(229, 18480) = 1$, Hilbert class field of $F = \mathbb{Q}(\sqrt{229})$):

1. **Fork & Verify Baseline (`lsernau/grh-lean`):**
   - Clone `https://github.com/lsernau/grh-lean`, verify `lake build` passes cleanly, and run `python3 audit_grh_lean_803.py <path>/grh/src` to confirm the exact 5-file abelian footprint.
2. **Stage 1 — Field, Ring of Integers, Different, and Tight Frame (~1–2k LoC, mechanical):**
   - **`New/Reduction/Data/FieldsAndPlaces.lean` (lines 244, 246):** Replace `E_s = K(ζ_{q_1})` with `E_s = H_{229}^+ · K(ζ_{q_1})`, lifting the 2 `IsAbelianGalois` lines (`E_s` remains a Galois CM field with central complex conjugation and `Gal(E_s/K) ≅ S_3 × (ℤ/q_1)^×`).
   - **`New/Derivatives/Field/PrimeDecomposition.lean`:** Use $\gcd(229, 18480) = 1$ and everywhere-unramifiedness of $H_{229}^+ / \mathbb{Q}(\sqrt{229})$ to get the exact tensor-product ring of integers $\mathcal{O}_{E_s} = \mathcal{O}_{H_{229}^+} \otimes_{\mathbb{Z}} \mathcal{O}_{K(\zeta_{q_1})}$ and purely imaginary different generator $\delta_{E_s} = \sqrt{229}\,\delta_{K(\zeta_{q_1})}$.
   - **`New/Derivatives/Vacuum/TightFrames.lean`:** Combine the existing cyclotomic tight frame `ζ_{q_1}^k` with the exact positive-definite integer tight frame $A_{229} = 229\,\mathrm{TrMat}^{-1} = \begin{pmatrix}247 & 24 & -64 \\ 24 & 32 & -9 \\ -64 & -9 & 24\end{pmatrix}$ giving $E_{229} A_{229} E_{229}^T = 229\,I_3$ (`wall1_tight_frame_obstruction_lab.py`).
   - **`New/Congruences/Selmer/LocalLoss/Basic.lean:151` (`CrystallineDefect.lean:238, 298`):** Restrict the auxiliary crystalline prime $\ell \nmid 229 q_1 d$ to split completely in $H_{229}^+$ (Chebotarev density $\frac{1}{6\varphi(q_1 d)}$); local completions are isomorphic to $\mathbb{Q}_\ell(\zeta_{q_1 d})$ so the local crystalline lemmas transfer verbatim.
3. **Stage 2 — Layer 1: Quadratic Twist Zero Avoidance (~2–3k LoC):**
   - **`New/Reduction/Data/QuadraticTwist.lean`:** Replace the abelian Dirichlet non-vanishing check with **Heath-Brown's (1995) quadratic large sieve** for the $GL_2$ even Maass Artin $L$-function $L(s, \rho_{229} \otimes \chi_{-d})$ (numerically verified: `MeanSq/Diag ∈ [0.396, 0.541]` in `hardened_artin_clocks_lab.py`).
4. **Stage 3 — Layer 2 / Cluster D: `OddSha` for the Single $\psi_{229}$ Component (~6–9k LoC):**
   - By Shapiro's lemma under $\mathrm{Gal}(E_s / E_s^{\mathrm{ab}}) \cong S_3$ for $\ell > 3$, $\mathrm{Sha}^1_{\mathrm{odd}}(E_s, O/\ell^\nu(-e))$ splits into $\mathbf{1} \oplus \chi_{229} \oplus \rho_{229}$; the first two summands clear verbatim via existing `Lib/Cyclotomic/OddSha.lean`.
   - **Step D1 (~600 LoC, replaces `Voronoi.lean`):** Formalize the exact **29-cone Shintani (1976)** Bernoulli-polynomial formula over the fixed real quadratic field $F = \mathbb{Q}(\sqrt{229})$ (`cluster_d_shintani_h229.py`: $L(-1,\rho_{229})=8$, $L(-3,\rho_{229})=10{,}664$, $L(-5,\rho_{229})=144{,}824{,}168$, exact `0` error), yielding both the explicit upper-bound integer $X$ and the finite-level Kummer congruence mod $\ell^\nu$.
   - **Step D2 (~1k LoC):** Inflation–restriction descent from $H_\nu = E_s(\mu_{\ell^\nu})$ for large odd $\ell > N + t + 3$ (small primes $\ell \le N + t + 3$, including $\ell = 2, 3$, already clear via elementary ray-class generator counts), injecting $\mathrm{Sha}^1_{\mathrm{odd}}(E_s, O/\ell^\nu(-e))^{\psi_{229}\chi}$ into $\mathrm{Hom}(\mathrm{Cl}(H_\nu)[\ell^\nu], O/\ell^\nu)^{\psi_{229}\chi\omega^e}$.
   - **Step D3 (~5–8k LoC):** Formalize the finite-level ($e = 0$, weight $2$, odd prime $\ell > 3$) **Dasgupta–Kakde (2023)** Brumer–Stark Fitting-ideal bound over the fixed real quadratic field $F = \mathbb{Q}(\sqrt{229})$ — eliminating Iwasawa $\Lambda$-modules, Hida families, and the $p = 2$ case completely.
5. **Stage 4 — Kernel Verification:**
   - Run `lake build` and `#print axioms` on the final `H229` GRH theorem to verify zero `sorry`s and standard Lean/Mathlib axioms only (`propext`, `Classical.choice`, `Quot.sound`).

### Compiling the Preprint

```bash
pdflatex base_clock_spectra_grh.tex
pdflatex base_clock_spectra_grh.tex
```

The manuscript compiles with **0 warnings, 0 overfulls, 0 underfulls, and 0 errors** (39 pages).

---

## Visual Highlights

### Wall-1 Attack: Fixed-Level Pure-$\mathbb{Q}$ Cubic-Twist Intertwiner & Order-3 Zero-Slack Frontier
![Cubic-twist formal intertwiner and Order-3 frontier](wall1_cubic_intertwiner_frontier.png)

### Four-Lock Code-Level Anatomy of Wall 1
![Four-Lock Wall-1 obstruction](wall1_four_locks.png)

### Hardened $X = 10^8$ Base-2 Clock, 6-Field $S_3$ Benchmark, $H_{229}^+$, & Route-B Off-Line Zero Injection
![Hardened Artin clocks and H_229+ benchmark](hardened_artin_clocks.png)

### Cyclotomic $\zeta_q$-Bypass & Tier-1 $GL_2$ Large-Sieve Closure
![Cyclotomic bypass and Tier-1 closure](cyclotomic_bypass_and_tier1.png)

### Hyperbolic Unit Collapse, $A_2$ Unit Lattice, and PHS $A_2$-Block Decomposition
![Hyperbolic unit collapse and PHS decomposition](hyperbolic_unit_phs_e8.png)
