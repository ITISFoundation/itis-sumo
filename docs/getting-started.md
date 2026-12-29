# Getting started

## Install

You can install *itis-sumo* via standard Python package distribution (OS-agnostic):

```sh
# uv is the recommended tool to manage your python installation and packages
uv add itis-sumo
# or alternatively
python3 -m pip install itis-sumo
```

## Validate your installation
```sh
uv run itis-sumo validate
# or
python3 -m itis-sumo validate ## TODO check this works!!
```

## Sample data from a model
Samples from the original model must be provided for the surrogate to fit the relationship between parameters and QoIs. [Sim4Life]'s [Modeling Intelligence] allows the seamless generation of such samples; alternatively, you might create or upload your own samples.


```python
## TODO define a workable example w an analytic EM potential (square decay) w sphere radius, media conductivity and measuring distance (?) as parameters. Then tell story about a nerve in that environment, taking the AF (d2V/dz) and surface charge density (?)
```


## Train your first surrogate model

itis-sumo trains on whatever `x -> y` observations you already have — from a simulator, an experiment, a spreadsheet. Here we fake 30 noisy observations of a made-up `stress = f(length, width)` relationship so the tutorial doesn't depend on external data:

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

## ...
