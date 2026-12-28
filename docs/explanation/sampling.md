# Sampling

A surrogate reproduces the simulation inside the region its samples cover, and the evenness
of that reproduction depends on how the samples were placed. Placing the samples is a design
decision, taken before the first expensive run.

## Domain

The **domain** of a variable is the region it may be explored over: its bounds and its scale.
Taken together, the variable domains bound the region a surrogate reproduces, and beyond them
a prediction is an extrapolation. Bounds and scale are the modeler's choices, although
observed data usually suggests both. A logarithmic scale explores a variable by orders of
magnitude rather than by equal steps.

A domain is not a distribution, and sampling works on the domain. The
[Glossary](../reference/glossary.md) states the distinction.

## Design of experiments

A **design of experiments** is a plan for spending a fixed budget of simulations. Each sample
costs one run of the expensive model, and the budget is set by time or money, not by what
would be informative.

A deterministic simulation returns the same response for the same inputs, so replication
carries no information (Forrester 2008). The budget buys distinct design points instead, and
the plan decides where they sit.

Accuracy follows sample density, so a clumped design leaves the sparse regions poorly
represented. Uniform accuracy over the domain therefore requires an even spread of samples,
the space-filling requirement that replaces the orthogonality and replication physical
experiments value (Forrester 2008).

## Factorial grids

The full factorial plan fixes a number of levels per variable and runs every combination, so
its sample count is the product of the levels.

The lattice is regular, but its projection onto any one axis collapses onto that variable's
levels, so few distinct values of each variable are tested. The design misses a response that
changes quickly between two adjacent levels, and it never places a sample between lattice
points (Forrester 2008).

## Curse of dimensionality

The cost of a factorial plan grows exponentially in the number of variables: k variables at
n levels each need nᵏ samples. Ten levels and eight variables ask for 10⁸ runs.

This is the curse of dimensionality, and it puts a full factorial out of reach beyond a
handful of variables. Screening — deciding which variables deserve samples at all — is the
first task of a fixed budget (Forrester 2008).

## Random, factorial and Latin hypercube plans

Random sampling draws every variable independently and uniformly. It accepts any number of
samples and imposes no structure, but it clusters. With a small budget, the gaps between the
clusters are large (Forrester 2008).

Latin hypercube sampling (LHS) spreads the samples evenly along every axis. The range of
every variable is divided into as many equal strata as there are samples.

One sample falls in each stratum of each variable, and the pairing of strata between variables
is random (McKay, Beckman & Conover 1979). Every variable is therefore tested at as many
distinct values as there are samples, while the pairs formed across variables depend on the
seed. The stratum count equals the sample count, so the design fixes the budget, and a larger
budget later means a new design.

Each plan trades the budget against coverage differently:

| Plan | Any number of samples? | Even on each axis? | Fills the space? |
|---|---|---|---|
| Full factorial | No, the product of the levels | Even, but few distinct values | Yes, at nᵏ cost |
| Random | Yes | No | Not reliably, worst for few samples |
| LHS | Yes, but fixed in advance | Yes, one sample per stratum | Not guaranteed; needs a criterion |

![Three panels of thirty-six samples in two variables, drawn by random sampling, a full
factorial grid and Latin hypercube sampling. Ticks below and beside each panel are the
samples' projections onto the two axes.](../assets/examples/sampling_plans.svg)

*Thirty-six samples of two variables under each plan, with their projections onto both axes
as ticks. The factorial projection leaves six distinct values per variable. The Latin
hypercube projection fills all thirty-six strata on both axes. The random projection
clusters and leaves gaps.*

## Space-filling criteria

Stratification is a claim about each axis in isolation, and it says nothing about the
interior of the domain. A randomized Latin hypercube can cluster while keeping one sample per
stratum on every axis. Space-filling criteria judge the design by the distances between its
samples, measured on the unit design, where every variable spans the same interval.

- **Maximin** maximizes the smallest distance between two samples, so the closest pair is as
  far apart as the design allows (Johnson, Moore & Ylvisaker 1990).
- **Minimax** minimizes the largest distance from any location in the domain to its nearest
  sample, which bounds the size of the largest gap (Johnson, Moore & Ylvisaker 1990).
- **Morris–Mitchell** sums the pairwise distances raised to a negative power *q*, a smoother
  objective than the maximin minimum that a search can improve (Morris & Mitchell 1995).

## Sampling in itis-sumo

Two public workflows place samples, and both are in the
[Consumer API](../reference/api.md). `generate_lhs_samples` draws a Latin hypercube design
over the given domains. `generate_grid_samples` builds a full factorial design from a point
count per variable.

The unit design maps onto each variable through that variable's domain, so a linear domain is
filled uniformly and a logarithmic domain log-uniformly. The draw takes a seed with a default
value, so the same seed reproduces the same table.

Without a criterion the design is a plain randomized Latin hypercube. `criterion="maximin"`
draws five such designs, measures the smallest pairwise distance in each, and returns the
design where that distance is largest. The comparison is made on the unit design, before the
scale mapping, so the units of the variables do not change the ranking.

The search covers five candidates, so the design is the best of five random draws, not an
optimized one.

## Limitations

- A plain Latin hypercube guarantees one sample per stratum on every axis, and nothing
  further. It does not control the correlation between variables, and it does not guarantee
  that the interior is covered.
- A logarithmic domain must be strictly positive. A bound at or below zero is rejected.

## References

- Forrester, Sóbester & Keane (2008). *Engineering Design via Surrogate Modelling: A
  Practical Guide*. Wiley. <https://doi.org/10.1002/9780470770801>
- McKay, Beckman & Conover (1979). A comparison of three methods for selecting values of
  input variables in the analysis of output from a computer code. *Technometrics*, 21(2),
  239–245. <https://doi.org/10.2307/1268522>
- Johnson, Moore & Ylvisaker (1990). Minimax and maximin distance designs. *Journal of
  Statistical Planning and Inference*, 26(2), 131–148.
  <https://doi.org/10.1016/0378-3758(90)90122-B>
- Morris & Mitchell (1995). Exploratory designs for computational experiments. *Journal of
  Statistical Planning and Inference*, 43(3), 381–402.
  <https://doi.org/10.1016/0378-3758(94)00035-T>
