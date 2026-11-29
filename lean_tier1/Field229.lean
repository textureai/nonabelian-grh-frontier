import Mathlib

/-!
# Tier 1 Base Field: The Prime-Discriminant Totally Real S₃ Field H₂₂₉⁺

This module establishes the foundational algebraic and Galois-theoretic facts for
the Tier 1 non-abelian GRH target: the splitting field `H₂₂₉⁺` of
`f₂₂₉(X) = X³ - 4X - 1`, which is the Hilbert class field of the real quadratic
field `F = ℚ(√229)` (`h⁺ = h = 3`, prime discriminant `229`).
-/

open Polynomial

namespace Tier1

/-- The defining cubic polynomial `X³ - 4X - 1` over `ℤ` for `H₂₂₉⁺`. -/
noncomputable def f229Z : ℤ[X] := X ^ 3 - C 4 * X - C 1

/-- The defining cubic polynomial `X³ - 4X - 1` over `ℚ`. -/
noncomputable def f229Q : ℚ[X] := X ^ 3 - C 4 * X - C 1

/-- `229` is a prime number. -/
theorem prime_229 : Nat.Prime 229 := by norm_num

/-- The discriminant `-4 p³ - 27 q²` of `X³ + p X + q = X³ - 4 X - 1` is `229`. -/
theorem disc_f229 : (-4 : ℤ) * (-4) ^ 3 - 27 * (-1) ^ 2 = 229 := by norm_num

/-- `229` is not a square in `ℚ` (since `229` is prime). -/
theorem not_isSquare_229 : ¬ IsSquare (229 : ℚ) := by
  rintro ⟨r, hr⟩
  have hsq : r ^ 2 = 229 := by rw [sq, ← hr]
  have hden : (r.den : ℤ) ^ 2 * 229 = r.num ^ 2 := by
    have hq : (r.num : ℚ) ^ 2 / (r.den : ℚ) ^ 2 = 229 := by
      rw [← div_pow, Rat.num_div_den, hsq]
    have hden_ne : ((r.den : ℚ) ^ 2) ≠ 0 := by positivity [r.den_pos]
    have hmul : (r.num : ℚ) ^ 2 = 229 * (r.den : ℚ) ^ 2 := (div_eq_iff hden_ne).1 hq
    exact_mod_cast (by linarith : (r.den : ℚ) ^ 2 * 229 = (r.num : ℚ) ^ 2)
  have hdvd_sq : (229 : ℤ) ∣ r.num ^ 2 := ⟨(r.den : ℤ) ^ 2, by linarith⟩
  have hp : Prime (229 : ℤ) := Int.prime_iff_natAbs_prime.2 prime_229
  have hdvd_num : (229 : ℤ) ∣ r.num := hp.dvd_of_dvd_pow hdvd_sq
  rcases hdvd_num with ⟨k, hk⟩
  have hden_dvd_sq : (229 : ℤ) ∣ (r.den : ℤ) ^ 2 := by
    refine ⟨k ^ 2, ?_⟩
    rw [hk] at hden
    linarith
  have hden_dvd : (229 : ℤ) ∣ (r.den : ℤ) := hp.dvd_of_dvd_pow hden_dvd_sq
  have hnat_num : 229 ∣ r.num.natAbs := Int.natCast_dvd.1 ⟨k, hk⟩
  have hnat_den : 229 ∣ r.den := Int.natCast_dvd_natCast.1 hden_dvd
  have hcop : Nat.Coprime r.num.natAbs r.den := r.reduced
  have hdvd_one : 229 ∣ 1 := hcop ▸ Nat.dvd_gcd hnat_num hnat_den
  norm_num at hdvd_one

/-- `f₂₂₉` has three distinct real roots (in `(-2, -1)`, `(-1, 0)`, and `(2, 3)`),
so its splitting field `H₂₂₉⁺` is totally real. -/
theorem f229_three_real_roots :
    ∃ r₁ r₂ r₃ : ℝ, r₁ < r₂ ∧ r₂ < r₃ ∧
      (r₁ ^ 3 - 4 * r₁ - 1 = 0) ∧
      (r₂ ^ 3 - 4 * r₂ - 1 = 0) ∧
      (r₃ ^ 3 - 4 * r₃ - 1 = 0) := by
  let g : ℝ → ℝ := fun x ↦ x ^ 3 - 4 * x - 1
  have hcont : Continuous g := by fun_prop
  have hg_m2 : g (-2) = -1 := by norm_num [g]
  have hg_m1 : g (-1) = 2 := by norm_num [g]
  have hg_0  : g 0 = -1 := by norm_num [g]
  have hg_2  : g 2 = -1 := by norm_num [g]
  have hg_3  : g 3 = 14 := by norm_num [g]
  have h1 : (0 : ℝ) ∈ Set.Icc (g (-2)) (g (-1)) := by rw [hg_m2, hg_m1]; norm_num
  have h2 : (0 : ℝ) ∈ Set.Icc (g 0) (g (-1)) := by rw [hg_0, hg_m1]; norm_num
  have h3 : (0 : ℝ) ∈ Set.Icc (g 2) (g 3) := by rw [hg_2, hg_3]; norm_num
  obtain ⟨r₁, hr₁_mem, hr₁_zero⟩ := intermediate_value_Icc (by norm_num : (-2 : ℝ) ≤ -1) hcont.continuousOn h1
  obtain ⟨r₂, hr₂_mem, hr₂_zero⟩ := intermediate_value_Icc' (by norm_num : (-1 : ℝ) ≤ 0) hcont.continuousOn h2
  obtain ⟨r₃, hr₃_mem, hr₃_zero⟩ := intermediate_value_Icc (by norm_num : (2 : ℝ) ≤ 3) hcont.continuousOn h3
  have hr₁_ne : r₁ ≠ -1 := by intro h; rw [h, hg_m1] at hr₁_zero; norm_num at hr₁_zero
  have hr₂_ne : r₂ ≠ -1 := by intro h; rw [h, hg_m1] at hr₂_zero; norm_num at hr₂_zero
  have hr₁_lt : r₁ < -1 := lt_of_le_of_ne hr₁_mem.2 hr₁_ne
  have hr₂_gt : -1 < r₂ := lt_of_le_of_ne hr₂_mem.1 hr₂_ne.symm
  refine ⟨r₁, r₂, r₃, hr₁_lt.trans hr₂_gt, by linarith [hr₂_mem.2, hr₃_mem.1],
    hr₁_zero, hr₂_zero, hr₃_zero⟩

/-- `f₂₂₉(X) = X³ - 4X - 1` has no rational roots. -/
theorem f229_no_rat_root (q : ℚ) : Polynomial.eval q f229Q ≠ 0 := by
  intro hq
  have heval : q ^ 3 - 4 * q - 1 = 0 := by
    simpa [f229Q] using hq
  have hden_pos : (0 : ℚ) < q.den := Nat.cast_pos.2 q.den_pos
  have hmul : (q.num : ℚ) ^ 3 - 4 * (q.num : ℚ) * (q.den : ℚ) ^ 2 - (q.den : ℚ) ^ 3 = 0 := by
    have hq_eq : q = (q.num : ℚ) / (q.den : ℚ) := (Rat.num_div_den q).symm
    rw [hq_eq] at heval
    field_simp [hden_pos.ne'] at heval
    linarith
  have hint : q.num ^ 3 - 4 * q.num * (q.den : ℤ) ^ 2 - (q.den : ℤ) ^ 3 = 0 := by
    exact_mod_cast hmul
  have hnum_dvd : q.num ∣ (q.den : ℤ) ^ 3 := ⟨q.num ^ 2 - 4 * (q.den : ℤ) ^ 2, by linarith⟩
  have hden_dvd : (q.den : ℤ) ∣ q.num ^ 3 := ⟨4 * q.num * (q.den : ℤ) + (q.den : ℤ) ^ 2, by linarith⟩
  have hcop : IsCoprime q.num (q.den : ℤ) := Int.isCoprime_iff_nat_coprime.2 q.reduced
  have hnum_unit : IsUnit q.num := (hcop.pow_right (n := 3)).isUnit_of_dvd' dvd_rfl hnum_dvd
  have hden_unit : IsUnit (q.den : ℤ) := (hcop.symm.pow_right (n := 3)).isUnit_of_dvd' dvd_rfl hden_dvd
  have hden_eq : (q.den : ℤ) = 1 := by
    rcases Int.isUnit_iff.1 hden_unit with h | h
    · exact h
    · omega
  rcases Int.isUnit_iff.1 hnum_unit with hnum_eq | hnum_eq <;> rw [hnum_eq, hden_eq] at hint <;> norm_num at hint

/-- `f₂₂₉(X) = X³ - 4X - 1` is irreducible over `ℚ`. -/
theorem f229_irreducible_Q : Irreducible f229Q := by
  have hdeg : f229Q.natDegree = 3 := by
    unfold f229Q
    compute_degree!
  have hne : f229Q ≠ 0 := by intro h; rw [h] at hdeg; norm_num at hdeg
  have h_no_deg1 : ∀ p : ℚ[X], p ∣ f229Q → p.natDegree ≠ 1 := by
    intro p ⟨q, hpq⟩ hp1
    have hp_ne : p ≠ 0 := by intro h; rw [h, zero_mul] at hpq; exact hne hpq
    have hroot : Polynomial.eval (-p.coeff 0 / p.coeff 1) p = 0 := by
      have hlc : p.coeff 1 ≠ 0 := by
        rw [← hp1]; exact Polynomial.leadingCoeff_ne_zero.2 hp_ne
      have hp_eq : p = C (p.coeff 1) * X + C (p.coeff 0) :=
        Polynomial.eq_X_add_C_of_degree_le_one (Polynomial.degree_le_of_natDegree_le hp1.le)
      set r := -p.coeff 0 / p.coeff 1
      calc Polynomial.eval r p
          = Polynomial.eval r (C (p.coeff 1) * X + C (p.coeff 0)) := by rw [← hp_eq]
        _ = p.coeff 1 * r + p.coeff 0 := by simp
        _ = 0 := by simp only [r]; field_simp [hlc]; ring
    have hfroot : Polynomial.eval (-p.coeff 0 / p.coeff 1) f229Q = 0 := by
      rw [hpq, Polynomial.eval_mul, hroot, zero_mul]
    exact f229_no_rat_root _ hfroot
  refine ⟨?_, ?_⟩
  · intro hu
    have h0 := Polynomial.natDegree_eq_zero_of_isUnit hu
    omega
  · intro a b hab
    have ha_ne : a ≠ 0 := by intro h; rw [h, zero_mul] at hab; exact hne hab
    have hb_ne : b ≠ 0 := by intro h; rw [h, mul_zero] at hab; exact hne hab
    have hsum : a.natDegree + b.natDegree = 3 := by
      rw [← Polynomial.natDegree_mul ha_ne hb_ne, ← hab, hdeg]
    have ha1 : a.natDegree ≠ 1 := h_no_deg1 a ⟨b, hab⟩
    have hb1 : b.natDegree ≠ 1 := h_no_deg1 b ⟨a, by rw [mul_comm]; exact hab⟩
    rcases (by omega : a.natDegree = 0 ∨ b.natDegree = 0) with ha0 | hb0
    · left
      rw [Polynomial.isUnit_iff_degree_eq_zero, Polynomial.degree_eq_natDegree ha_ne, ha0]
      rfl
    · right
      rw [Polynomial.isUnit_iff_degree_eq_zero, Polynomial.degree_eq_natDegree hb_ne, hb0]
      rfl

/-- **Wall-1 Central-Conjugation Contrast (Group-Theoretic Core).**
(1) In `Equiv.Perm (Fin 3) × ZMod 2` (modeling `Gal(H₂₂₉⁺(√-d)/ℚ)`),
complex conjugation `c = (1, 1)` lies in the center, so `H₂₂₉⁺(√-d)` is a CM field
and clears Wall 1.
(2) In `Equiv.Perm (Fin 3)` (modeling `Gal(ℚ(ζ₃, 2^(1/3))/ℚ)`), any transposition
`swap 0 1` fails to lie in the center, enforcing Wall 1. -/
theorem wall1_cm_central_vs_noncentral :
    (∀ g : Equiv.Perm (Fin 3) × ZMod 2,
      ((1 : Equiv.Perm (Fin 3)), (1 : ZMod 2)) * g = g * ((1 : Equiv.Perm (Fin 3)), (1 : ZMod 2))) ∧
    (∃ g : Equiv.Perm (Fin 3), Equiv.swap (0 : Fin 3) 1 * g ≠ g * Equiv.swap (0 : Fin 3) 1) := by
  refine ⟨fun ⟨σ, a⟩ ↦ ?_, Equiv.swap 1 2, ?_⟩
  · ext x <;> simp [mul_comm]
  · decide

end Tier1
