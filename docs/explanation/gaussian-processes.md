# Gaussian Process Regression
<!-- 
Background theory — see [Reference → Config](../reference/config.md) for how
the `gaussian_process surfpack` block is actually composed and shipped to
Dakota, and [Worked examples](../tutorials/examples.md) for a runnable fit. 
-->

## Gaussian Processes

A Gaussian Process (GP) is a **probability distribution over functions**. It is defined via a covariance function — the **kernel** \(k(\mathbf{x}, \mathbf{x}')\) — such that for *any* finite set of input points \(\mathbf{x}_1, \ldots, \mathbf{x}_n\), the corresponding function values \(f(\mathbf{x}_1), \ldots, f(\mathbf{x}_n)\) are jointly Gaussian:

\[
\begin{pmatrix} f(\mathbf{x}_1) \\ \vdots \\ f(\mathbf{x}_n) \end{pmatrix}
\sim \mathcal{N}(\mathbf{0}, K), \qquad K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)
\]

The kernel encodes the assumption "inputs that are close together produce outputs that are close together" - while points far apart provide little information about each other. The most common kernel function is the Radial Basis Function (RBF) kernel:

\[
k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\left(-\frac{1}{2}
\sum_{i=1}^d \frac{(x_i - x_i')^2}{\ell_i^2}\right)
\]

- \(\sigma_f^2\) — **signal variance**: how much the response function is expected to vary overall.
- \(\ell_i\) — per-dimension **length scale**: how far you have to move along input dimension \(i\) before the function value is expected to change appreciably. A short length scale means a wiggly function needing dense sampling to estimate confidently, while a long length scale means a smooth, slowly-varying function that a few points characterize well.

## Fitting: prior → posterior, conditioned on training data

Conditioning on the training set collapses the GP prior (all functions are equally likely) down to a **posterior distribution over functions that pass through the training points**. Then, at a new query point \(\mathbf{x}_*\), the posterior predictive distribution is itself Gaussian, with closed-form mean and variance:

\[
\mu(\mathbf{x}_*) = \mathbf{k}_*^\top K^{-1} \mathbf{y}
\]

\[
\sigma^2(\mathbf{x}_*) = k(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^\top K^{-1} \mathbf{k}_*
\]

where: 
- \(\mathbf{k}_*\) is the vector of kernel values between \(\mathbf{x}_*\) and every training point
- $K$ is the Gram matrix, composed of the kernel function evaluated at all training points

The mean and variance functions can be represented as a line / plane / hyperplane, while variance is often represented as shaded bands around it — narrow near training points and widening when far from any training point. Moreover, while a GP is mathematically able to provide predictions outside the training ranges, they will have very large uncertainty bands, as the distance with any known training points widens.

## Hyperparameter fitting

Signal variance \(\sigma_f^2\) and length scales \(\ell_i\) are not manually tunable — they are fit by maximizing the marginal likelihood of the observed training data under the GP prior:

\[
\log p(\mathbf{y} \mid X) = -\frac{1}{2}\mathbf{y}^\top (K+\sigma_n^2 I)^{-1}\mathbf{y}
- \frac{1}{2}\log|K+\sigma_n^2 I| - \frac{n}{2}\log 2\pi
\]

This objective balances fit quality (first term - how well does this kernel explain the observed $\mathbf{y}$ ) against complexity (second term penalizes high-covariance kernels, needlessly wiggly/informative) without need for regularization hyperparameters tuned by hand.

## Comparison with other regression methods
Other regression methods (polynomial fitting, neural networks, direct RBF kernel regression) lack one or several of the advantages of GPs:

- none of them provides an estimation of the response variance - which is key in establishing confidence on the surrogate model
- a bad choice of hyperparameters can produce significantly affected results
- more powerful fitting capabilities than polynomial and RBF approaches
 <!-- [TODO double-check that claim above] -->
- neural networks need several orders of magnitude more data to fit reliably - self-defeating in a context where data (high-fidelity computational simulations) is expensive

## Known Limitations
- GPs are known to suffer from the *curse of dimensionality* [TODO expand]
- Large training datasets (thousands of samples) can hinder performance, as GP fitting involves inversion ($\mathcal{O}(N^3)$) of the Gram matrix.
- *itis-sumo* operates under the noiseless GP assumption - computational experiments are considered deterministic and exact. Substantial deviation of this hypothesis might affect the quality of the surrogate fit. 
- While GPs are robust estimators that do not need large amounts of data, GP regression cannot overcome a too sparse training dataset which does not sufficiently represent the variability in the underlying model.

## Reference
*itis-sumo* relies on the Surfpack implementation distributed within the Dakota software toolkit — see [the Surfack documentation](https://dakota.sandia.gov/surfpack/) for further details.

<!-- 

The decisive reason for this codebase specifically: **every downstream
consumer of the surrogate needs the variance, not just the mean.**

- [Cross-validation](../reference/evaluate.md#cross-validation)
metrics (RMSE, R²) only need the mean — but
- Prediction-interval coverage checks
([Category F](../verification-validation.md#category-f-uq-propagation))
need \(\sigma(\mathbf{x})\) to construct the interval in the first place.
- The manual UQ-propagation pathway
([Reference → Evaluate](../reference/evaluate.md#uncertainty-propagation))
explicitly injects each prediction's own \(\hat\sigma\) via an erfinv
transform before propagating — this only works because the surrogate
reports per-point variance natively (`V8df` in [SPEC.md](../about/spec.md) — the
`{output}_std_hat` column comes straight from the GP posterior, not a
side-channel estimate).
- MOGA optimization ([Reference → MOGA](../reference/moga.md)) over a
surrogate is only trustworthy in regions the GP is actually confident about
— a design that looks optimal purely because the surrogate is
under-constrained there (wide \(\sigma\)) is a modeling artifact, not a real
optimum, and \(\sigma(\mathbf{x})\) is exactly the signal that would catch
that.

None of the alternatives in the table above give you that variance signal for
free — a GP does, which is why it's the one surrogate family used throughout
this pipeline (Dakota/Surfpack's `gaussian_process` model type — see
`V14nm` in [SPEC.md](../about/spec.md): itis-sumo deliberately avoids also vendoring
a standalone `surfpack` dependency, relying on the wheel's built-in GP path
instead).

## Where the theory shows up as a testable claim

Every abstract point above corresponds to something itis-sumo's test suite
actually checks against a real (unmocked) Dakota GP fit, not just asserts in
prose:

- *"Narrow uncertainty at training points, wide between them"* →
`test_variance_near_zero_at_training_points_grows_away`
([Category B](../verification-validation.md#category-b-surrogate-model-accuracy)).
- *"More training points ⇒ better fit"* →
`test_convergence_with_training_size` /
`test_crossvalidation_rmse_improves_with_more_data`.
- *"Stated uncertainty is calibrated, not just present"* →
the prediction-interval coverage tests under
[Category F](../verification-validation.md#category-f-uq-propagation).
- *"Sparse sampling under-covers a genuinely wiggly function"* → the
deliberately-adversarial `test_undersampled_oscillation_uncertainty_is_underestimated`
— a case where the GP's own calibration breaks down because the training
design didn't resolve the function's actual length scale, included precisely
so this isn't overstated as "GPs are always well-calibrated."

See [Worked examples](../tutorials/examples.md) for the code and figures. -->
