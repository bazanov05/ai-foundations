# Gradient-Based Optimization Algorithms from Scratch

Implementation and comparative analysis of four first-order optimization algorithms—**Gradient Descent (`GD`)**, **Gradient Descent with Momentum (`GDWithMomentum`)**, **AdaGrad (`ADAGrad`)**, and **Adam (`Adam`)**—built from scratch in NumPy and evaluated on the **Sphere** and **Matyas** benchmark functions.

## Core Idea and Implementation

1. **Numerical Gradient Estimation (`compute_gradient`):**
   - Approximates partial derivatives using the central difference scheme: (*f*(*x* + *h* · *e*<sub>*i*</sub>) − *f*(*x* − *h* · *e*<sub>*i*</sub>)) / (2*h*) with *h* = 10<sup>−5</sup>, achieving *O*(*h*<sup>2</sup>) truncation accuracy while avoiding floating-point round-off loss.

2. **Stateful Optimizer Hierarchy (`Optimizer`):**
   - **`GD`:** Vanilla gradient descent step *x* ← *x* − *lr* · ∇*f*(*x*).
   - **`GDWithMomentum`:** Accumulates velocity *v* ← *βv* + ∇*f*(*x*) (*β* = 0.9) to accelerate across consistent slopes and dampen oscillations.
   - **`ADAGrad`:** Scales the learning rate per coordinate by the inverse square root of accumulated squared gradients *G* ← *G* + (∇*f*(*x*))<sup>2</sup>.
   - **`Adam`:** Combines bias-corrected first-moment (*m̂*, *β*<sub>1</sub> = 0.9) and second-moment (*v̂*, *β*<sub>2</sub> = 0.999) estimates for adaptive, per-coordinate step normalization.

3. **Optimization Loop & Experiment Runner (`optimize`, `OptimizationExperiment`):**
   - Terminates when the Euclidean gradient norm drops below `tolerance = 1e-6`, when `max_iterations` is reached, or when *f*(*x*) > 10<sup>15</sup> (recording authentic numerical divergence without artificial coordinate clipping).
   - Generates 2 × 2 logarithmic convergence grids across learning rates `[0.01, 0.05, 0.1, 0.5, 1.0, 1.1]` and 3D surface trajectory plots from three distinct starting points (`[10.0, -10.0]`, `[8.0, 8.0]`, and `[-7.0, 2.0]`).

## Key Experimental Results

- **Learning Rate Sensitivity (`[10.0, -10.0]`, 100-iteration limit):**
  - **Sphere Function (*f*(*x*) = *x*<sub>1</sub><sup>2</sup> + *x*<sub>2</sub><sup>2</sup>):** `GD` with *lr* = 0.1 converges smoothly in 77 iterations, while *lr* = 0.5 reaches (0, 0) in a single step since *x*<sub>*k*+1</sub> = *x*<sub>*k*</sub>(1 − 2 · *lr*). At *lr* = 1.0, `GD` oscillates indefinitely between `[10, -10]` and `[-10, 10]`, and at *lr* = 1.1 it diverges past 10<sup>15</sup> in 81 steps. By contrast, `GDWithMomentum` dampens updates at *lr* ∈ {1.0, 1.1}, slowly descending toward 10<sup>−2</sup> instead of exploding.
  - **Matyas Function (*f*(*x*) = 0.26(*x*<sub>1</sub><sup>2</sup> + *x*<sub>2</sub><sup>2</sup>) − 0.48*x*<sub>1</sub>*x*<sub>2</sub>):** Along the symmetric line *x*<sub>2</sub> = −*x*<sub>1</sub>, the gradient equals the coordinate vector itself, reducing `GD` updates to *x*<sub>*k*+1</sub> = *x*<sub>*k*</sub>(1 − *lr*). Consequently, *lr* = 1.0 hits (0, 0) in 1 step, *lr* = 1.1 converges in 8 steps, and *lr* = 0.5 takes 24 steps.
- **3D Trajectory Behavior (*lr* = 0.1, 1,000-iteration limit):**
  - **Symmetrical Bowl vs. Narrow Valley:** On the Sphere landscape, `GD` and `GDWithMomentum` follow straight paths in the (*X*<sub>1</sub>, *X*<sub>2</sub>) plane (with Momentum overshooting and oscillating across the minimum), whereas on the Matyas landscape the steep side walls pull `GD` rapidly into the narrow *x*<sub>1</sub> ≈ *x*<sub>2</sub> valley floor before turning toward the origin.
  - **Adaptive Per-Axis Scaling (`Adam` & `ADAGrad`):** From the asymmetrical start `[-7.0, 2.0]`, independent coordinate normalization causes `Adam` and `ADAGrad` to take roughly equal initial steps along both axes—zeroing out the shorter *X*<sub>2</sub> coordinate first and bending sharply along *X*<sub>1</sub>. Across all starting points, `ADAGrad` fails to reach the 10<sup>−6</sup> gradient tolerance within 1,000 iterations at *lr* = 0.1 due to monotonic step-size decay.