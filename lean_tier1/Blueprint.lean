import Tier1.Field229
import Tier1.Shintani229
import Tier1.OneSidedCriterion
import Main

open Complex Filter Real

namespace Tier1

/-- Typed contract for the three remaining Tier 1 engine stages (Stages 2–4) on `L_ρ = L(s, ρ₂₂₉)`. -/
structure Tier1Engine (L_ρ : ℂ → ℂ) : Prop where
  entire : ∀ s : ℂ, AnalyticAt ℂ L_ρ s
  ne_zero_ge_one : ∀ s : ℂ, 1 ≤ s.re → L_ρ s ≠ 0
  symm : ∀ s : ℂ, 0 < s.re → s.re < 1 → L_ρ s = 0 → L_ρ (1 - s) = 0
  exists_polar_oneSided :
    ∀ (β : ℝ), 1 / 2 < β → ∀ (ρ : ℂ), β < ρ.re →
      ∃ (E : ℝ → ℝ) (r : ℂ → ℂ) (m : ℂ → ℕ) (C : ℝ),
        0 < C ∧
        New.IsPolar E r ∧
        (∀ᶠ v : ℝ in atTop, E v ≤ Real.exp ((β - 1) * v)) ∧
        (∀ s : ℂ, β < s.re → |s.im| ≤ |ρ.im| →
          r s = ((analyticOrderNatAt L_ρ s + m s : ℕ) : ℂ) / ((C : ℂ) * (s * (1 - s)))) ∧
        (∀ x : ℝ, 1 ≤ x → m x = 0)

/-- **End-to-End Conditional Reduction for GRH(H₂₂₉⁺).** -/
theorem tier1_grh_of_engine {L_ρ : ℂ → ℂ} (eng : Tier1Engine L_ρ) :
    ∀ s : ℂ, 0 < s.re → s.re < 1 → L_ρ s = 0 → s.re = 1 / 2 := by
  have h_right : ∀ ρ : ℂ, 1 / 2 < ρ.re → ρ ≠ 1 → L_ρ ρ ≠ 0 := by
    intro ρ hρ hρ1
    obtain ⟨β, hβ, hβρ⟩ := exists_between hρ
    obtain ⟨E, r, m, C, hC, h_polar, h_exp, hr, hm⟩ := eng.exists_polar_oneSided β hβ ρ hβρ
    have h_no_real : ∀ x : ℝ, 1 ≤ x → analyticOrderNatAt L_ρ x = 0 ∧ m x = 0 := by
      intro x hx
      refine ⟨?_, hm x hx⟩
      have hne : L_ρ x ≠ 0 := eng.ne_zero_ge_one x (by simpa using hx)
      have hzero : analyticOrderAt L_ρ x = 0 :=
        (eng.entire x).analyticOrderAt_eq_zero.2 hne
      simp [analyticOrderNatAt, hzero]
    have h_ne_top : analyticOrderAt L_ρ ρ ≠ ⊤ := by
      intro h_top
      have h_ev : L_ρ =ᶠ[nhds ρ] 0 := analyticOrderAt_eq_top.1 h_top
      have h_eq : Set.EqOn L_ρ 0 Set.univ :=
        AnalyticOnNhd.eqOn_zero_of_preconnected_of_eventuallyEq_zero
          (fun z _ ↦ eng.entire z) isPreconnected_univ (Set.mem_univ ρ) h_ev
      exact eng.ne_zero_ge_one 1 (by norm_num) (h_eq (Set.mem_univ 1))
    exact artin_ne_zero_of_isPolar_oneSided hβ hC hρ1 hβρ h_polar h_exp hr h_no_real
      (eng.entire ρ) h_ne_top
  intro s h0 h1 hz
  exact artin_zeros_on_line_of_right_half_plane h_right eng.symm h0 h1 hz

end Tier1
