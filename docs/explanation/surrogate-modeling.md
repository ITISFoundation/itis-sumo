# Surrogate modeling
This page aims to present the rationale and advantages of surrogate modeling, as well as discuss its limitations. Other sections of the documentation cover [getting started]() and [detailed workflows]() - please refer to those for hands-on material.

## The problem: experiments are expensive, design spaces are large

A laboratory experiment or a physics/engineering computational simulation produces a response $y$ from a set of fixed parameters $ \mathbf{x}$:

\[
y = f(\mathbf{x}), \qquad \mathbf{x} \in \R^D
\]

where \(f\) is a complex evaluation process involving substantial physical / computational resources. Characterization, design, optimization, and uncertainty analysis all require evaluating \(f\) at *many* points — a systematic optimizer might need thousands of evaluations to converge; a robustness study propagating input uncertainty through \(f\) needs enough samples to characterize an output distribution. Running that many real laboratory or high-fidelity computer experiments is simply not affordable. 

## Why surrogate modeling
**Surrogate modeling** (also called *metamodeling*) sidesteps this:

1 - run the expensive \(f\) a comparatively small number of times (tens to low hundreds) to produce a *training set*
2 - fit a cheap approximation \(\hat{f}(\mathbf{x}) \approx f(\mathbf{x})\) to those observations
3 - run everything downstream ([response characterization](../reference/evaluate.md), [optimization](../reference/moga.md), [sensitivity analysis](../reference/sensitivity-uq.md), [uncertainty propagation](../reference/sensitivity-uq.md)) against
\(\hat{f}\), running thousands of evaluations in seconds instead of days or weeks.
4 - validate final results on the original, high-fidelity experiments


## Establishing confidence on the surrogate model

The entire value proposition rests on one assumption: **\(\hat{f}\) generalizes well enough between training points that decisions made against it match decisions that would have been made against \(f\) itself.** Therefore, *itis-sumo* provides a broad set of tools aimed at thoroughly testing this assumption. 

<!-- 
Everything in itis-sumo's [verification & validation report](../verification-validation.md) is ultimately testing that assumption on functions where the right answer is known analytically. 
-->

## Sampling

The quality of a surrogate model relies on the quality of its underlying training dataset. Techniques from [design-of-experiments sampling](../reference/sampling.md) allow to maximize the information content and reduce the number of evaluations to accurately represent \(f\). Nonetheless, it is important to assess the behaviour of \(f\) to ensure adequate representation:


- **Smoothness:** surrogate models estimate values by assuming nearby inputs produce nearby outputs. A smooth, slowly-varying \(f\) (e.g. a linear or quadratic response) needs few training points to fit near-exactly. A highly oscillatory or discontinuous \(f\) needs many more points to avoid aliasing (predicting a falsely smooth function due to undersampling).
- **Dimensionality:** the volume of the parameter space grows exponentially with the number of dimensions \(D\), thus, for a fixed or linearly-scaling sampling budget, the D-dimensional distance between training points increases rapidly — this is the *curse of dimensionality*. The same 30 training points that densely cover a 1D interval cover very little volume of a 10D hypercube.
- **Noise:** if \(f\) itself is stochastic (Monte Carlo simulators, measurement noise), the surrogate is fitting a moving target, and therefore the achievable accuracy is bounded by the noise floor, no matter the size of the training set.


; moreover, different tools to understand the distribution of your samples and their quality are available. 


## Why not just fit a polynomial?

Classical response-surface methodology historically used low-order polynomial
regression (quadratic response surfaces). This still shows up (e.g. as one
term in polynomial-chaos UQ methods) but has a structural weakness for
engineering design work: a plain least-squares polynomial fit gives you a
point prediction and nothing else — no notion of *how much to trust* that
prediction at a given query point. A polynomial extrapolating wildly into a
region with zero nearby training data looks exactly as confident as one
interpolating between two nearby points. For design decisions and — especially
— uncertainty quantification, that missing confidence signal is the whole
problem. This is the direct motivation for the next page:
[Gaussian Processes](gaussian-processes.md), the surrogate family itis-sumo
uses, which produce a predictive *distribution* (mean **and** variance) at
every query point instead of a bare number.

## The recurring accuracy questions

Whatever surrogate family is used, three questions have to be answered before
trusting it for a real decision, and each maps directly onto part of the
itis-sumo pipeline:

1. **Does it reproduce the training data?** (sanity floor — see  [Category B](../verification-validation.md#category-b-surrogate-model-accuracy))
2. **Does it generalize to unseen points?** — answered via  [cross-validation](../reference/evaluate.md#cross-validation):  hold out a fold of training data, fit on the rest, check prediction error on  the held-out fold. itis-sumo runs both Dakota-native and a manual K-fold CV  pathway (the latter is the one whose numbers are independently verified —  see [Categories C–E](../verification-validation.md#evaluation-pathways-categories-ce)).
3. **Is its stated uncertainty calibrated?** — a surrogate that's *wrong* is  recoverable if it *knows* it's wrong (wide predictive interval); a  surrogate that's confidently wrong is dangerous. This is checked via  prediction-interval coverage tests (does the true value fall inside the  surrogate's claimed 95% interval roughly 95% of the time?) — see  [Category F](../verification-validation.md#category-f-uq-propagation) — and  is the reason GPs, which report variance natively, are structurally better  suited to this whole workflow than point-prediction-only methods.

See [Worked examples](../tutorials/examples.md) for a from-scratch, runnable demonstration
of a surrogate fit and its uncertainty band on a known function.
