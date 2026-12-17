# Getting started

Install itis-sumo, then cross-validate a surrogate built from a table of samples.

## Install

```sh
uv sync
uv run itis-sumo validate   # engine probe: the Dakota wheel must resolve
```

If `validate` fails, the Dakota engine wheel did not resolve. That is an install
problem, and nothing below works until it passes.

## Cross-validate a surrogate

Pass a table of samples (one row per sample) and name the input columns and the
response. The names below are the ones defined in the [Glossary](reference/glossary.md).

```python
import numpy as np
import pandas as pd

from itis_sumo.api import cross_validate

rng = np.random.default_rng(42)
width = rng.uniform(0.0, 1.0, size=30)
height = rng.uniform(0.0, 1.0, size=30)
stress = 3.0 * width + 2.0 * height**2 + rng.normal(0, 0.05, size=30)
samples = pd.DataFrame({"width": width, "height": height, "stress": stress})

result = cross_validate(samples, variables=["width", "height"], response="stress")
print(result.predicted[:3])  # held-out predictions, in the units of `stress`
print(result.warnings)       # anything that went wrong but did not stop the run
```

Every prediction comes from a surrogate that never saw that sample. The other
workflows and the error types are in the [Consumer API](reference/api.md).
