---
hide:
  - navigation
  - toc
---
# Surrogate modeling at your fingertips


[Quick Start :material-rocket-launch:](tutorials/getting-started.md){ .md-button .md-button--primary }
[Workflows :material-sitemap:](how-to/cross-validate.md){ .md-button }

> From models to insight, design and confidence. 

High-fidelity in-silico simulations can provide deep understanding on complex systems. Nonetheless, clarifying the role of design decisions and uncertain parameters in the results, and their interplay, is often computationally unfeasible, while crucially needed for design optimization and establishing model confidence.

*itis-sumo* provides the ability to build, validate and use fast **su**rrogate **mo**dels via Python scripting environment --- moving from high-fidelity models to design decisions, sensitivity quantification, and optimized results in minutes.

*itis-sumo* underpins the *Modeling Intelligence* suite of *Sim4Life*, providing transparent workflows, full reproducibility, thorough validation, and wide customization options for advanced users. We provide battle-tested application workflows and reports, while stating clearly the assumptions and limitations so you can fulfill your own needs confidently.

> Need support? Have questions? Please reach out at support@sim4life.io. 

> Found a problem? Have an idea? *itis-sumo* is open-source - please create an issue, or customize the capabilities in your own fork - community contributions are very welcome. 


## What you can do

<div class="grid cards" markdown>

- :material-flask-outline: __Train surrogates__
  Build GP / polynomial surrogates on simulation data — in-process via the
  Dakota wheel, no shell-outs.

- :material-chart-line: __Quantify sensitivity__
  Sobol' indices and UQ propagation with `scipy.stats`, on top of your
  already-built surrogate.

- :material-check-all: __Cross-validate__
  Rigorous surrogate evaluation with explicit-seed sampling and honest
  error metrics (RMSE, R²).

- :material-dna: __Multi-objective optimization__
  Find Pareto fronts with MOGA without leaving the Python API.

- :material-filter: __Preprocess__
  Normalize / rename training variables before fit and inverse-transform
  after, via `DataPreprocessor`.

- :material-book-open-page-variant: __Worked examples__
  Real Dakota fits validated against closed-form analytical solutions, with
  figures.

</div>
