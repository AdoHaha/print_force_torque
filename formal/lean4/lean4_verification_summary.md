[SensorDerivations.lean](<paper/v1.3/formal/SensorDerivations.lean>) compiled with the requested `lake env lean` command against Mathlib v4.35.0-rc2 with **zero errors, zero warnings, and zero sorries**. `#print axioms` checked all 22 public theorems. Each depends only on `propext`, `Classical.choice`, and `Quot.sound`.

The file proves:

1. **Work duality.** Scaling the wrench and displacement preserves their dot product.
2. **Equilibrium orthogonality.** The exact 120° port geometry gives the paper’s diagonal Gram matrix for every positive \(R_1,R_2,L_*\) and every real \(t_1\).
3. **Ideal sensitivity and conditioning.** The closed-form sensitivity is a two-sided inverse, and its Gram matrix has the stated reciprocal diagonal. All six nominal squared singular values are verified with multiplicities, including \(\sigma_{\min}^2=1/3\), \(\sigma_{\max}^2=12800/14475=512/579\), and \(\kappa^2=512/193\). Lean certifies \(1.628<\kappa<1.629\) and \(0.940<\sigma(M_{xy}/L_*)<0.941\).
4. **Dimple depth invariance.** Moving the contact point along the probe axis leaves the torque unchanged.
5. **Route 1 exactness.** A positive centered deadweight recovers the common gain exactly and decodes every wrench under the uniform-gain model.
6. **Reciprocity and noise.** The condensed flange compliance in Eq. S1 is symmetric and satisfies Maxwell–Betti reciprocity. The proofs also cover the per-frame L1 bound, the variance inequality, and the finite-frame standard-deviation bound with arbitrary channel correlations.