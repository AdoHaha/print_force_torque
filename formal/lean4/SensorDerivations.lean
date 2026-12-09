import Mathlib

/-!
# Six-axis force–torque sensor derivations

The wrench order is `(Mₓ, Mᵧ, M_z, Fₓ, Fᵧ, F_z)`. The displacement order is
`(θₓ, θᵧ, θ_z, pₓ, pᵧ, p_z)`. The bridge order is the three upper ports followed by
the three lower ports. Lengths are in metres. Equation and section references are to
`manuscript.tex` and `supplementary.tex` in version 1.3 of the paper.
-/

open Matrix
open scoped BigOperators Matrix

namespace SensorDerivations

noncomputable section

abbrev Vec3 := Fin 3 → ℝ
abbrev Vec6 := Fin 6 → ℝ
abbrev Mat6 := Matrix (Fin 6) (Fin 6) ℝ

/-- The diagonal of the work-dual scaling matrix. -/
def scaleDiagonal (L : ℝ) : Vec6 := ![L, L, L, 1, 1, 1]

/-- The paper's scaling matrix `D_s`. -/
def scaleMatrix (L : ℝ) : Mat6 := diagonal (scaleDiagonal L)

private theorem scaleMatrix_det_isUnit {L : ℝ} (hL : 0 < L) :
    IsUnit (scaleMatrix L).det := by
  rw [scaleMatrix, det_diagonal, isUnit_iff_ne_zero, Finset.prod_ne_zero_iff]
  intro i _
  fin_cases i <;> simp [scaleDiagonal, hL.ne']

/-- Equation (1). The scaled wrench and displacement preserve virtual work. -/
theorem work_duality {L : ℝ} (hL : 0 < L) (W q : Vec6) :
    ((scaleMatrix L)⁻¹ *ᵥ W) ⬝ᵥ (scaleMatrix L *ᵥ q) = W ⬝ᵥ q := by
  calc
    _ = q ⬝ᵥ ((scaleMatrix L) *ᵥ ((scaleMatrix L)⁻¹ *ᵥ W)) := by
      simpa only [scaleMatrix, diagonal_transpose] using
        dotProduct_transpose_mulVec (scaleMatrix L) ((scaleMatrix L)⁻¹ *ᵥ W) q
    _ = W ⬝ᵥ q := by
      rw [mulVec_mulVec, mul_nonsing_inv _ (scaleMatrix_det_isUnit hL), one_mulVec, dotProduct_comm]

/-- Upper live-port azimuths. -/
def upperAngle : Fin 3 → ℝ := ![0, 2 * Real.pi / 3, 4 * Real.pi / 3]

/-- Lower cell azimuths. -/
def lowerAngle : Fin 3 → ℝ := ![Real.pi / 3, Real.pi, 5 * Real.pi / 3]

/-- The upper live-port x coordinate, including the tangential offset. -/
def upperX (R₁ t₁ : ℝ) (i : Fin 3) : ℝ :=
  R₁ * Real.cos (upperAngle i) - t₁ * Real.sin (upperAngle i)

/-- The upper live-port y coordinate, including the tangential offset. -/
def upperY (R₁ t₁ : ℝ) (i : Fin 3) : ℝ :=
  R₁ * Real.sin (upperAngle i) + t₁ * Real.cos (upperAngle i)

/-- Equation (2). The map from bridge forces to the normalized wrench. -/
def equilibriumMatrix (R₁ R₂ t₁ L : ℝ) : Mat6 :=
  !![upperY R₁ t₁ 0 / L, upperY R₁ t₁ 1 / L, upperY R₁ t₁ 2 / L, 0, 0, 0;
     -(upperX R₁ t₁ 0) / L, -(upperX R₁ t₁ 1) / L, -(upperX R₁ t₁ 2) / L, 0, 0, 0;
     0, 0, 0, R₂ / L, R₂ / L, R₂ / L;
     0, 0, 0, -Real.sin (lowerAngle 0), -Real.sin (lowerAngle 1), -Real.sin (lowerAngle 2);
     0, 0, 0, Real.cos (lowerAngle 0), Real.cos (lowerAngle 1), Real.cos (lowerAngle 2);
     1, 1, 1, 0, 0, 0]

/-- The diagonal of the Gram matrix in Equation (3). -/
def equilibriumGramDiagonal (R₁ R₂ t₁ L : ℝ) : Vec6 :=
  ![3 * (R₁ ^ 2 + t₁ ^ 2) / (2 * L ^ 2), 3 * (R₁ ^ 2 + t₁ ^ 2) / (2 * L ^ 2),
    3 * R₂ ^ 2 / L ^ 2, 3 / 2, 3 / 2, 3]

private theorem upper_cos (i : Fin 3) :
    Real.cos (upperAngle i) = ![1, -(1 / 2), -(1 / 2)] i := by
  have h₁ : (2 * Real.pi / 3) = Real.pi - Real.pi / 3 := by ring
  have h₂ : (4 * Real.pi / 3) = Real.pi / 3 + Real.pi := by ring
  fin_cases i <;> simp [upperAngle, h₁, h₂, Real.cos_pi_sub, Real.cos_add_pi, Real.cos_pi_div_three]

private theorem upper_sin (i : Fin 3) :
    Real.sin (upperAngle i) = ![0, √3 / 2, -(√3 / 2)] i := by
  have h₁ : (2 * Real.pi / 3) = Real.pi - Real.pi / 3 := by ring
  have h₂ : (4 * Real.pi / 3) = Real.pi / 3 + Real.pi := by ring
  fin_cases i <;> simp [upperAngle, h₁, h₂, Real.sin_pi_sub, Real.sin_add_pi, Real.sin_pi_div_three]

private theorem lower_cos (i : Fin 3) :
    Real.cos (lowerAngle i) = ![1 / 2, -1, 1 / 2] i := by
  have h₂ : (5 * Real.pi / 3) = 2 * Real.pi - Real.pi / 3 := by ring
  fin_cases i <;> simp [lowerAngle, h₂, Real.cos_two_pi_sub, Real.cos_pi_div_three]

private theorem lower_sin (i : Fin 3) :
    Real.sin (lowerAngle i) = ![√3 / 2, 0, -(√3 / 2)] i := by
  have h₂ : (5 * Real.pi / 3) = 2 * Real.pi - Real.pi / 3 := by ring
  fin_cases i <;> simp [lowerAngle, h₂, Real.sin_two_pi_sub, Real.sin_pi_div_three]

/-- Equation (3). The six equilibrium rows are mutually orthogonal with the given squared norms. -/
theorem equilibrium_gram (R₁ R₂ t₁ L : ℝ) :
    equilibriumMatrix R₁ R₂ t₁ L * (equilibriumMatrix R₁ R₂ t₁ L)ᵀ =
      diagonal (equilibriumGramDiagonal R₁ R₂ t₁ L) := by
  have hs : (√(3 : ℝ)) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [equilibriumMatrix, equilibriumGramDiagonal, Matrix.mul_apply, Fin.sum_univ_six,
      diagonal_apply, upperX, upperY, upper_cos, upper_sin, lower_cos, lower_sin,
      div_eq_mul_inv, _root_.mul_inv_rev, inv_pow]
  all_goals ring_nf <;> simp only [hs] <;> ring

/-- The closed-form diagonal of the inverse Gram matrix. -/
def sensitivityGramDiagonal (R₁ R₂ t₁ L : ℝ) : Vec6 :=
  ![2 * L ^ 2 / (3 * (R₁ ^ 2 + t₁ ^ 2)), 2 * L ^ 2 / (3 * (R₁ ^ 2 + t₁ ^ 2)),
    L ^ 2 / (3 * R₂ ^ 2), 2 / 3, 2 / 3, 1 / 3]

private theorem equilibriumGramDiagonal_pos {R₁ R₂ t₁ L : ℝ}
    (h₁ : 0 < R₁) (h₂ : 0 < R₂) (hL : 0 < L) (i : Fin 6) :
    0 < equilibriumGramDiagonal R₁ R₂ t₁ L i := by
  fin_cases i <;> simp [equilibriumGramDiagonal] <;> positivity

private theorem sensitivityGramDiagonal_eq_inv (R₁ R₂ t₁ L : ℝ) (i : Fin 6) :
    sensitivityGramDiagonal R₁ R₂ t₁ L i = (equilibriumGramDiagonal R₁ R₂ t₁ L i)⁻¹ := by
  fin_cases i <;> norm_num [sensitivityGramDiagonal, equilibriumGramDiagonal, inv_div]

private theorem equilibrium_gram_mul_inverse {R₁ R₂ t₁ L : ℝ}
    (h₁ : 0 < R₁) (h₂ : 0 < R₂) (hL : 0 < L) :
    diagonal (equilibriumGramDiagonal R₁ R₂ t₁ L) *
      diagonal (sensitivityGramDiagonal R₁ R₂ t₁ L) = 1 := by
  rw [diagonal_mul_diagonal, ← diagonal_one]
  congr 1
  funext i
  simp [sensitivityGramDiagonal_eq_inv, (equilibriumGramDiagonal_pos h₁ h₂ hL i).ne']

/-- The inverse of the equilibrium Gram matrix, with its entries given in closed form. -/
theorem equilibrium_gram_inverse {R₁ R₂ t₁ L : ℝ} (h₁ : 0 < R₁) (h₂ : 0 < R₂) (hL : 0 < L) :
    (equilibriumMatrix R₁ R₂ t₁ L * (equilibriumMatrix R₁ R₂ t₁ L)ᵀ)⁻¹ =
      diagonal (sensitivityGramDiagonal R₁ R₂ t₁ L) := by
  rw [equilibrium_gram]
  exact inv_eq_right_inv (equilibrium_gram_mul_inverse h₁ h₂ hL)

/-- The ideal sensitivity `H_ideal = Āᵀ (Ā Āᵀ)⁻¹`. -/
def idealSensitivity (R₁ R₂ t₁ L : ℝ) : Mat6 :=
  let A := equilibriumMatrix R₁ R₂ t₁ L
  Aᵀ * (A * Aᵀ)⁻¹

/-- The closed-form ideal sensitivity is a right inverse of equilibrium. -/
theorem equilibrium_mul_idealSensitivity {R₁ R₂ t₁ L : ℝ}
    (h₁ : 0 < R₁) (h₂ : 0 < R₂) (hL : 0 < L) :
    equilibriumMatrix R₁ R₂ t₁ L * idealSensitivity R₁ R₂ t₁ L = 1 := by
  rw [idealSensitivity, ← Matrix.mul_assoc, equilibrium_gram_inverse h₁ h₂ hL, equilibrium_gram]
  exact equilibrium_gram_mul_inverse h₁ h₂ hL

/-- The closed-form ideal sensitivity is a left inverse of equilibrium. -/
theorem idealSensitivity_mul_equilibrium {R₁ R₂ t₁ L : ℝ}
    (h₁ : 0 < R₁) (h₂ : 0 < R₂) (hL : 0 < L) :
    idealSensitivity R₁ R₂ t₁ L * equilibriumMatrix R₁ R₂ t₁ L = 1 :=
  mul_eq_one_comm.mp (equilibrium_mul_idealSensitivity h₁ h₂ hL)

/-- The ideal sensitivity equals the matrix inverse of equilibrium. -/
theorem idealSensitivity_eq_inverse {R₁ R₂ t₁ L : ℝ}
    (h₁ : 0 < R₁) (h₂ : 0 < R₂) (hL : 0 < L) :
    idealSensitivity R₁ R₂ t₁ L = (equilibriumMatrix R₁ R₂ t₁ L)⁻¹ :=
  (inv_eq_right_inv (equilibrium_mul_idealSensitivity h₁ h₂ hL)).symm

/-- The Gram matrix of ideal sensitivity has the reciprocal equilibrium norms on its diagonal. -/
theorem idealSensitivity_gram {R₁ R₂ t₁ L : ℝ} (h₁ : 0 < R₁) (h₂ : 0 < R₂) (hL : 0 < L) :
    (idealSensitivity R₁ R₂ t₁ L)ᵀ * idealSensitivity R₁ R₂ t₁ L =
      diagonal (sensitivityGramDiagonal R₁ R₂ t₁ L) := by
  rw [idealSensitivity, equilibrium_gram_inverse h₁ h₂ hL, transpose_mul, transpose_transpose,
    diagonal_transpose, Matrix.mul_assoc, ← Matrix.mul_assoc (equilibriumMatrix R₁ R₂ t₁ L),
    equilibrium_gram, equilibrium_gram_mul_inverse h₁ h₂ hL, Matrix.mul_one]

/-- Each normalized wrench coordinate is a right singular direction of ideal sensitivity. -/
theorem idealSensitivity_gram_axis {R₁ R₂ t₁ L : ℝ} (h₁ : 0 < R₁) (h₂ : 0 < R₂)
    (hL : 0 < L) (i : Fin 6) :
    ((idealSensitivity R₁ R₂ t₁ L)ᵀ * idealSensitivity R₁ R₂ t₁ L) *ᵥ
      (Pi.single i (1 : ℝ)) = sensitivityGramDiagonal R₁ R₂ t₁ L i • Pi.single i (1 : ℝ) := by
  rw [idealSensitivity_gram h₁ h₂ hL]
  ext j
  by_cases h : j = i
  · subst j
    simp [mulVec_diagonal, Pi.smul_apply]
  · simp [mulVec_diagonal, Pi.smul_apply, Pi.single_eq_of_ne h]

section NominalGeometry

/-- The ideal sensitivity at the paper's nominal geometry, with lengths in metres. -/
def nominalSensitivity : Mat6 := idealSensitivity (60 / 1000) (60 / 1000) (-35 / 1000) (80 / 1000)

/-- The six squared singular values at nominal geometry, in descending order. -/
def nominalSquaredValues : Vec6 := ![512 / 579, 512 / 579, 2 / 3, 2 / 3, 16 / 27, 1 / 3]

/-- The nominal singular values of the Euclidean linear map associated with the sensor. -/
def nominalSingularValue (i : ℕ) : ℝ := nominalSensitivity.toEuclideanLin.singularValues i

open Polynomial in
private theorem sq_singularValues_of_charpoly (H : Mat6) (d : Vec6) (hd : Antitone d)
    (hchar : (Hᵀ * H).charpoly = (diagonal d).charpoly) (i : Fin 6) :
    H.toEuclideanLin.singularValues i ^ 2 = d i := by
  let T := H.toEuclideanLin
  have hdim : Module.finrank ℝ (EuclideanSpace ℝ (Fin 6)) = 6 := by simp
  have hcomp : T.adjoint ∘ₗ T = (Hᵀ * H).toEuclideanLin := by
    dsimp only [T]
    rw [← Matrix.toEuclideanLin_conjTranspose_eq_adjoint, conjTranspose_eq_transpose_of_trivial]
    exact (Matrix.toLpLin_mul_same 2 Hᵀ H).symm
  have hpoly : (T.adjoint ∘ₗ T).charpoly = (diagonal d).charpoly := by
    rw [hcomp]
    change ((Matrix.toLpLin 2 2) (Hᵀ * H)).charpoly = _
    rw [Matrix.toLpLin_eq_toLin, Matrix.charpoly_toLin, hchar]
  have hRoots : (T.adjoint ∘ₗ T).charpoly.roots = (List.ofFn d : Multiset ℝ) := by
    rw [hpoly, Matrix.charpoly_diagonal, Polynomial.roots_prod]
    · simp_rw [Polynomial.roots_X_sub_C]
      rw [Multiset.bind_singleton, Fin.univ_val_map]
    · simp [Finset.prod_ne_zero_iff, Polynomial.X_sub_C_ne_zero]
  have hSorted := T.isSymmetric_adjoint_comp_self.sort_roots_charpoly_eq_eigenvalues hdim
  have hRe : (RCLike.re : ℝ → ℝ) = id := rfl
  rw [hRoots, hRe, Multiset.map_id, Multiset.coe_sort, List.mergeSort_of_pairwise] at hSorted
  · rw [T.sq_singularValues_fin hdim, ← List.ofFn_inj.mp hSorted]
  · simp_rw [decide_eq_true_eq, ← List.sortedGE_iff_pairwise]
    exact hd.sortedGE_ofFn

/-- All six squared singular values at the nominal geometry, with multiplicities. -/
theorem nominal_singular_values_squared (i : Fin 6) :
    nominalSingularValue i ^ 2 = nominalSquaredValues i := by
  have hGram : nominalSensitivityᵀ * nominalSensitivity =
      diagonal (![512 / 579, 512 / 579, 16 / 27, 2 / 3, 2 / 3, 1 / 3] : Vec6) := by
    rw [nominalSensitivity, idealSensitivity_gram (by norm_num) (by norm_num) (by norm_num)]
    congr 1
    funext j
    fin_cases j <;> norm_num [sensitivityGramDiagonal]
  apply sq_singularValues_of_charpoly
  · intro j k hjk
    fin_cases j <;> fin_cases k <;> norm_num [Fin.le_def] at hjk <;>
      norm_num [nominalSquaredValues]
  · rw [hGram, Matrix.charpoly_diagonal, Matrix.charpoly_diagonal]
    simp only [Fin.prod_univ_six, nominalSquaredValues, Matrix.cons_val]
    ac_rfl

/-- The 2-norm condition number at nominal geometry. -/
def nominalConditionNumber : ℝ := nominalSingularValue 0 / nominalSingularValue 5

/-- The minimum and maximum squared singular values and the squared condition number. -/
theorem nominal_conditioning_squared :
    nominalSingularValue 5 ^ 2 = 1 / 3 ∧
      nominalSingularValue 0 ^ 2 = 512 / 579 ∧
      nominalSingularValue 0 ^ 2 = 12800 / 14475 ∧
      nominalConditionNumber ^ 2 = 512 / 193 := by
  have hMin : nominalSingularValue 5 ^ 2 = 1 / 3 := nominal_singular_values_squared 5
  have hMax : nominalSingularValue 0 ^ 2 = 512 / 579 := nominal_singular_values_squared 0
  refine ⟨hMin, hMax, ?_, ?_⟩
  · rw [hMax]
    norm_num
  · rw [nominalConditionNumber, div_pow, hMax, hMin]
    norm_num

private theorem nominalSingularValue_nonneg (i : ℕ) : 0 ≤ nominalSingularValue i :=
  nominalSensitivity.toEuclideanLin.singularValues_nonneg i

/-- Both normalized tipping axes have the same nominal singular value. -/
theorem nominal_tipping_singular_values :
    nominalSingularValue 0 = √(512 / 579) ∧ nominalSingularValue 1 = √(512 / 579) := by
  constructor
  · rw [← (nominal_conditioning_squared).2.1, Real.sqrt_sq (nominalSingularValue_nonneg 0)]
  · have h : nominalSingularValue 1 ^ 2 = 512 / 579 := nominal_singular_values_squared 1
    rw [← h, Real.sqrt_sq (nominalSingularValue_nonneg 1)]

/-- Certified intervals for the nominal condition number and both tipping singular values. -/
theorem nominal_conditioning_bounds :
    1.628 < nominalConditionNumber ∧ nominalConditionNumber < 1.629 ∧
      0.940 < nominalSingularValue 0 ∧ nominalSingularValue 0 < 0.941 ∧
      0.940 < nominalSingularValue 1 ∧ nominalSingularValue 1 < 0.941 := by
  have hκ : nominalConditionNumber = √(512 / 193) := by
    rw [← nominal_conditioning_squared.2.2.2, Real.sqrt_sq]
    exact div_nonneg (nominalSingularValue_nonneg 0) (nominalSingularValue_nonneg 5)
  rw [hκ, nominal_tipping_singular_values.1, nominal_tipping_singular_values.2]
  have hκlo : (1.628 : ℝ) < √(512 / 193) := (Real.lt_sqrt (by norm_num)).2 (by norm_num)
  have hκhi : √(512 / 193 : ℝ) < 1.629 := (Real.sqrt_lt (by norm_num) (by norm_num)).2 (by norm_num)
  have hσlo : (0.940 : ℝ) < √(512 / 579) := (Real.lt_sqrt (by norm_num)).2 (by norm_num)
  have hσhi : √(512 / 579 : ℝ) < 0.941 := (Real.sqrt_lt (by norm_num) (by norm_num)).2 (by norm_num)
  exact ⟨hκlo, hκhi, hσlo, hσhi, hσlo, hσhi⟩

end NominalGeometry

/-- A shift along the probe axis leaves the moment from the conical dimple unchanged. -/
theorem dimple_depth_invariance (r u : Vec3) (F depth : ℝ) :
    F • ((r + depth • u) ⨯₃ u) = F • (r ⨯₃ u) := by
  rw [map_add, map_smul]
  simp

/-- The FEM model decoder in Equation (4) maps signed bridge readings to a physical wrench. -/
def modelDecoder (L : ℝ) (H : Mat6) : Mat6 := scaleMatrix L * H⁻¹

/-- The vertical wrench basis vector. -/
def verticalAxis : Vec6 := Pi.single 5 1

/-- The centered deadweight produces a downward force only. -/
def deadweight (mg : ℝ) : Vec6 := -mg • verticalAxis

/-- The gain estimate in Equation (4). -/
def estimateGain (C : Mat6) (s rWt r₀ : Vec6) (mg : ℝ) : ℝ :=
  |verticalAxis ⬝ᵥ (C *ᵥ (diagonal s *ᵥ (rWt - r₀)))| / mg

/-- The Route 1 decoder in Equation (4). -/
def decode (C : Mat6) (s r r₀ : Vec6) (gain : ℝ) : Vec6 :=
  (1 / gain) • (C *ᵥ (diagonal s *ᵥ (r - r₀)))

private theorem polarity_mul_self (s : Vec6) (hs : ∀ i, s i = -1 ∨ s i = 1) :
    diagonal s * diagonal s = (1 : Mat6) := by
  rw [diagonal_mul_diagonal, ← diagonal_one]
  congr 1
  funext i
  rcases hs i with hi | hi <;> norm_num [hi]

private theorem modelDecoder_corrected_reading {L k : ℝ} (hL : 0 < L)
    {H : Mat6} (hH : IsUnit H.det) {s r r₀ W : Vec6}
    (hs : ∀ i, s i = -1 ∨ s i = 1)
    (hr : r - r₀ = k • (diagonal s *ᵥ (H *ᵥ ((scaleMatrix L)⁻¹ *ᵥ W)))) :
    modelDecoder L H *ᵥ (diagonal s *ᵥ (r - r₀)) = k • W := by
  have hSign (v : Vec6) : diagonal s *ᵥ (diagonal s *ᵥ v) = v := by
    rw [mulVec_mulVec, polarity_mul_self s hs, one_mulVec]
  have hModel : modelDecoder L H * H = scaleMatrix L := by
    rw [modelDecoder, Matrix.mul_assoc, nonsing_inv_mul _ hH, Matrix.mul_one]
  rw [hr, mulVec_smul, mulVec_smul, hSign, mulVec_mulVec _ (modelDecoder L H) H, hModel,
    mulVec_mulVec, mul_nonsing_inv _ (scaleMatrix_det_isUnit hL), one_mulVec]

/-- Equation (4). A positive centered deadweight recovers the common gain and decodes every load. -/
theorem route1_exact {L k mg : ℝ} (hL : 0 < L) (hk : 0 < k) (hmg : 0 < mg)
    {H : Mat6} (hH : IsUnit H.det) {s rWt r₀ : Vec6}
    (hs : ∀ i, s i = -1 ∨ s i = 1)
    (hWt : rWt - r₀ = k •
      (diagonal s *ᵥ (H *ᵥ ((scaleMatrix L)⁻¹ *ᵥ deadweight mg)))) :
    estimateGain (modelDecoder L H) s rWt r₀ mg = k ∧
      ∀ W r, r - r₀ = k • (diagonal s *ᵥ (H *ᵥ ((scaleMatrix L)⁻¹ *ᵥ W))) →
        decode (modelDecoder L H) s r r₀ (estimateGain (modelDecoder L H) s rWt r₀ mg) = W := by
  have hGain : estimateGain (modelDecoder L H) s rWt r₀ mg = k := by
    rw [estimateGain, modelDecoder_corrected_reading hL hH hs hWt, verticalAxis, single_dotProduct]
    simp [deadweight, verticalAxis, Pi.smul_apply, abs_mul, abs_of_pos hk, abs_of_pos hmg, hmg.ne']
  refine ⟨hGain, fun W r hr ↦ ?_⟩
  rw [hGain, decode, modelDecoder_corrected_reading hL hH hs hr, smul_smul]
  simp [hk.ne']

section Reciprocity

variable {n f : Type*} [Fintype n] [DecidableEq n]

/-- Equation (S1) loads the full system with `-P W̄` and extracts displacement with `Pᵀ`. -/
def flangeCompliance (K : Matrix n n ℝ) (P : Matrix n f ℝ) : Matrix f f ℝ :=
  -(Pᵀ * K⁻¹ * P)

/-- The embedding of a deck wrench into the last six rows of the 48-dimensional system. -/
def flangeEmbedding : Matrix (Fin 42 ⊕ Fin 6) (Fin 6) ℝ := Matrix.fromRows 0 1

/-- Solving the saddle-point equation and extracting the flange gives `x_flange = S_f W̄`. -/
theorem condensed_flange_response [Fintype f] (K : Matrix n n ℝ) (P : Matrix n f ℝ)
    (hK : IsUnit K.det) (W : f → ℝ) (state : n → ℝ)
    (hState : K *ᵥ state = -(P *ᵥ W)) :
    Pᵀ *ᵥ state = flangeCompliance K P *ᵥ W := by
  have h : state = -(K⁻¹ *ᵥ (P *ᵥ W)) := by
    calc
      state = K⁻¹ *ᵥ (K *ᵥ state) := by
        rw [mulVec_mulVec, nonsing_inv_mul _ hK, one_mulVec]
      _ = _ := by rw [hState, mulVec_neg]
  rw [h, mulVec_neg, flangeCompliance, neg_mulVec, ← mulVec_mulVec, ← mulVec_mulVec]

/-- Condensing a symmetric saddle-point system gives a symmetric flange compliance. -/
theorem flange_compliance_symmetric (K : Matrix n n ℝ) (P : Matrix n f ℝ) (hK : Kᵀ = K) :
    (flangeCompliance K P)ᵀ = flangeCompliance K P := by
  simp only [flangeCompliance, transpose_neg, transpose_mul, transpose_transpose,
    transpose_nonsing_inv, hK, Matrix.mul_assoc]

/-- Maxwell–Betti reciprocity for two independent normalized flange wrenches. -/
theorem maxwell_betti_reciprocity [Fintype f] (K : Matrix n n ℝ) (P : Matrix n f ℝ) (hK : Kᵀ = K)
    (U V : f → ℝ) :
    U ⬝ᵥ (flangeCompliance K P *ᵥ V) = V ⬝ᵥ (flangeCompliance K P *ᵥ U) := by
  simpa only [flange_compliance_symmetric K P hK] using
    dotProduct_transpose_mulVec (flangeCompliance K P) U V

/-- Equation (S1) specialized to the 42 internal and six flange coordinates. -/
theorem saddle_point_flange_response (K : Matrix (Fin 42 ⊕ Fin 6) (Fin 42 ⊕ Fin 6) ℝ)
    (hK : Kᵀ = K) (hInv : IsUnit K.det) (W : Vec6) (state : Fin 42 ⊕ Fin 6 → ℝ)
    (hState : K *ᵥ state = Sum.elim (0 : Fin 42 → ℝ) (-W)) :
    (fun i ↦ state (Sum.inr i)) = flangeCompliance K flangeEmbedding *ᵥ W ∧
      (flangeCompliance K flangeEmbedding)ᵀ = flangeCompliance K flangeEmbedding := by
  refine ⟨?_, flange_compliance_symmetric K flangeEmbedding hK⟩
  have hLoad : K *ᵥ state = -(flangeEmbedding *ᵥ W) := by
    rw [hState, flangeEmbedding, fromRows_mulVec, zero_mulVec, one_mulVec]
    funext a
    cases a <;> simp
  simpa [flangeEmbedding, transpose_fromRows, Function.comp_def] using
    condensed_flange_response K flangeEmbedding hInv W state hLoad

/-- The Schur complement of a symmetric block operator is symmetric. -/
theorem schur_complement_symmetric (A : Matrix n n ℝ) (B : Matrix n f ℝ) (D : Matrix f f ℝ)
    (hA : Aᵀ = A) (hD : Dᵀ = D) :
    (D - Bᵀ * A⁻¹ * B)ᵀ = D - Bᵀ * A⁻¹ * B := by
  simp only [transpose_sub, transpose_mul, transpose_transpose, transpose_nonsing_inv,
    hA, hD, Matrix.mul_assoc]

end Reciprocity

/-- Section 3.2. The decoded magnitude in each frame is bounded by the weighted L1 sum. -/
theorem decoded_frame_bound {iType jType : Type*} [Fintype jType]
    (C : Matrix iType jType ℝ) (v : jType → ℝ) (i : iType) :
    |(C *ᵥ v) i| ≤ ∑ j, |C i j| * |v j| := by
  simpa only [Matrix.mulVec, dotProduct, abs_mul] using
    (Finset.abs_sum_le_sum_abs (fun j ↦ C i j * v j) Finset.univ)

/-- The diagonal contribution to decoded variance is bounded by the squared weighted SD sum. -/
theorem decoded_variance_bound {iType jType : Type*} [Fintype jType]
    (C : Matrix iType jType ℝ) (σ : jType → ℝ) (hσ : ∀ j, 0 ≤ σ j) (i : iType) :
    (∑ j, (C i j * σ j) ^ 2) ≤ (∑ j, |C i j| * σ j) ^ 2 := by
  simpa only [mul_pow, sq_abs] using
    (Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ)
      (fun j _ ↦ mul_nonneg (abs_nonneg (C i j)) (hσ j)))

/-- The arithmetic mean of a channel across a finite set of frames. -/
def frameMean {tType : Type*} [Fintype tType] (v : tType → ℝ) : ℝ :=
  (∑ t, v t) / Fintype.card tType

/-- The centered standard deviation, with a common denominator for all channels.
Use the frame count for population SD or one less for sample SD. -/
def frameSD {tType : Type*} [Fintype tType] (denom : ℝ) (v : tType → ℝ) : ℝ :=
  (√denom)⁻¹ * ‖WithLp.toLp 2 (fun t ↦ v t - frameMean v)‖

/-- Section 3.2. The weighted channel SD sum bounds decoded SD for arbitrary correlated frames. -/
theorem decoded_frame_sd_bound {iType jType tType : Type*} [Fintype jType] [Fintype tType]
    (C : Matrix iType jType ℝ) (r : tType → jType → ℝ) (denom : ℝ) (i : iType) :
    frameSD denom (fun t ↦ (C *ᵥ r t) i) ≤
      ∑ j, |C i j| * frameSD denom (fun t ↦ r t j) := by
  have hMean : frameMean (fun t ↦ (C *ᵥ r t) i) =
      ∑ j, C i j * frameMean (fun t ↦ r t j) := by
    simp only [frameMean, Matrix.mulVec, dotProduct, div_eq_mul_inv]
    rw [Finset.sum_comm]
    simp only [Finset.sum_mul, Finset.mul_sum, mul_assoc]
  have hCentered :
      (fun t ↦ (C *ᵥ r t) i - frameMean (fun t' ↦ (C *ᵥ r t') i)) =
        ∑ j, C i j • (fun t ↦ r t j - frameMean (fun t' ↦ r t' j)) := by
    funext t
    rw [hMean, Finset.sum_apply]
    simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul, mul_sub,
      Finset.sum_sub_distrib]
  unfold frameSD
  rw [hCentered, WithLp.toLp_sum]
  simp only [WithLp.toLp_smul]
  refine (mul_le_mul_of_nonneg_left (norm_sum_le _ _) (by positivity)).trans_eq ?_
  simp only [norm_smul, Real.norm_eq_abs, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  ring

end

#print axioms work_duality
#print axioms equilibrium_gram
#print axioms equilibrium_gram_inverse
#print axioms equilibrium_mul_idealSensitivity
#print axioms idealSensitivity_mul_equilibrium
#print axioms idealSensitivity_eq_inverse
#print axioms idealSensitivity_gram
#print axioms idealSensitivity_gram_axis
#print axioms nominal_singular_values_squared
#print axioms nominal_conditioning_squared
#print axioms nominal_tipping_singular_values
#print axioms nominal_conditioning_bounds
#print axioms dimple_depth_invariance
#print axioms route1_exact
#print axioms condensed_flange_response
#print axioms flange_compliance_symmetric
#print axioms maxwell_betti_reciprocity
#print axioms saddle_point_flange_response
#print axioms schur_complement_symmetric
#print axioms decoded_frame_bound
#print axioms decoded_variance_bound
#print axioms decoded_frame_sd_bound

end SensorDerivations
