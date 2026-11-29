import Lib.Analytic.Landau

/-!
# Non-Abelian / Artin One-Sided Landau Criterion (Stage 1 of Tier 1)

This module lifts `New.IsPolar.landau` (imported directly from the compiled baseline
`Lib.Analytic.Landau`) from Dirichlet `L`-functions to arbitrary entire Artin /
automorphic `L`-functions (in particular `L(s, ρ₂₂₉)` of the totally real `S₃` Maass
form on `H₂₂₉⁺`).
-/

open Complex Filter Real

namespace Tier1

/-- **Generalized Non-Abelian One-Sided Criterion.**
Let `L_ρ : ℂ → ℂ` be an entire `L`-function (e.g., `L(s, ρ₂₂₉)`), let `β > 1/2`,
and suppose there exist a prime-sum remainder `E : ℝ → ℝ` and a residue function
`r : ℂ → ℂ` satisfying `New.IsPolar E r`, eventual upper bound `E v ≤ exp((β - 1) v)`,
and positive real-axis residues of the form `(analyticOrderNatAt L_ρ s + m s) / (C * s * (1 - s))`.
Then `L_ρ ρ ≠ 0` for every `ρ ≠ 1` with `β < re ρ`. -/
theorem artin_ne_zero_of_isPolar_oneSided
    {L_ρ : ℂ → ℂ} {E : ℝ → ℝ} {r : ℂ → ℂ} {m : ℂ → ℕ} {C β : ℝ} {ρ : ℂ}
    (hβ : 1 / 2 < β) (hC : 0 < C) (hρ_ne : ρ ≠ 1) (hρ_re : β < ρ.re)
    (h_polar : New.IsPolar E r)
    (h_exp : ∀ᶠ v : ℝ in atTop, E v ≤ Real.exp ((β - 1) * v))
    (hr : ∀ s : ℂ, β < s.re → |s.im| ≤ |ρ.im| →
      r s = ((analyticOrderNatAt L_ρ s + m s : ℕ) : ℂ) / ((C : ℂ) * (s * (1 - s))))
    (h_no_real_ge_one : ∀ x : ℝ, 1 ≤ x → analyticOrderNatAt L_ρ x = 0 ∧ m x = 0)
    (h_analytic : AnalyticAt ℂ L_ρ ρ)
    (h_ne_top : analyticOrderAt L_ρ ρ ≠ ⊤) :
    L_ρ ρ ≠ 0 := by
  have h_nonneg (x : ℝ) (hx : β < x) : 0 ≤ (r x).re := by
    have h_eq : r x = ((((analyticOrderNatAt L_ρ x + m x : ℕ) : ℝ) / (C * (x * (1 - x))) : ℝ) : ℂ) := by
      have := hr x (by simpa using hx) (by simp)
      simpa [Complex.ofReal_div, Complex.ofReal_mul, Complex.ofReal_sub, Complex.ofReal_one] using this
    rw [h_eq, Complex.ofReal_re]
    obtain hx_le | hx_ge := le_total x 1
    · have h_denom : 0 ≤ C * (x * (1 - x)) := by
        have hx_pos : 0 ≤ x := by linarith
        have h1x : 0 ≤ 1 - x := sub_nonneg.2 hx_le
        positivity
      exact div_nonneg (Nat.cast_nonneg _) h_denom
    · obtain ⟨hL, hm⟩ := h_no_real_ge_one x hx_ge
      simp [hL, hm]
  have h_landau : r ρ = 0 := h_polar.landau (by linarith) h_nonneg h_exp hρ_re
  have hρ_ne_zero : ρ ≠ 0 := Complex.ne_zero_of_re_pos (by linarith)
  have h_denom_ne : (C : ℂ) * (ρ * (1 - ρ)) ≠ 0 := by
    refine mul_ne_zero (Complex.ofReal_ne_zero.2 hC.ne') ?_
    exact mul_ne_zero hρ_ne_zero (sub_ne_zero.2 hρ_ne.symm)
  rw [hr ρ hρ_re le_rfl, div_eq_zero_iff] at h_landau
  have h_sum_zero : analyticOrderNatAt L_ρ ρ + m ρ = 0 := by
    have hnum : (((analyticOrderNatAt L_ρ ρ + m ρ : ℕ) : ℂ)) = 0 := h_landau.resolve_right h_denom_ne
    exact_mod_cast hnum
  have h_ord_zero : analyticOrderNatAt L_ρ ρ = 0 := Nat.eq_zero_of_add_eq_zero_right h_sum_zero
  rwa [← h_analytic.analyticOrderAt_eq_zero,
    ← Nat.cast_analyticOrderNatAt h_ne_top, Nat.cast_eq_zero]

/-- **Functional-Equation Symmetry Lemma.**
Any self-dual `L`-function with no zeros in `re s > 1/2` (except possibly at `s = 1`)
whose critical-strip zeros are symmetric under `s ↦ 1 - s` satisfies GRH on `0 < re s < 1`. -/
theorem artin_zeros_on_line_of_right_half_plane
    {L_ρ : ℂ → ℂ}
    (h_right : ∀ s : ℂ, 1 / 2 < s.re → s ≠ 1 → L_ρ s ≠ 0)
    (h_symm : ∀ s : ℂ, 0 < s.re → s.re < 1 → L_ρ s = 0 → L_ρ (1 - s) = 0)
    {s : ℂ} (h0 : 0 < s.re) (h1 : s.re < 1) (hz : L_ρ s = 0) :
    s.re = 1 / 2 := by
  have hs1 : s ≠ 1 := by intro h; rw [h] at h1; norm_num at h1
  have h1s1 : 1 - s ≠ 1 := by intro h; have : s = 0 := sub_eq_self.1 h; rw [this] at h0; norm_num at h0
  have h_le : s.re ≤ 1 / 2 := le_of_not_gt fun hgt ↦ h_right s hgt hs1 hz
  have h_le' : (1 - s).re ≤ 1 / 2 := le_of_not_gt fun hgt ↦ h_right (1 - s) hgt h1s1 (h_symm s h0 h1 hz)
  rw [Complex.sub_re, Complex.one_re] at h_le'
  linarith

end Tier1
