<p align="center">
  <strong>bayes</strong>
</p>

<p align="center">
  <em>Bayesian modelling with PyMC 6: one workflow, partial pooling, state space models and forecasts that return draws.</em>
</p>

<p align="center">
  <a href="https://github.com/sambaiga/bayesian-modelling/actions/workflows/ci.yaml"><img alt="CI" src="https://github.com/sambaiga/bayesian-modelling/actions/workflows/ci.yaml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.12%20%7C%203.13-0369a1">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-0369a1"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
  <a href="https://github.com/astral-sh/uv"><img alt="uv" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json"></a>
  <a href="https://www.conventionalcommits.org"><img alt="Conventional Commits" src="https://img.shields.io/badge/commits-conventional-1e293b"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#what-the-library-offers">Library</a> ·
  <a href="#applications">Applications</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#development">Development</a>
</p>

**bayes** is a small library for the Bayesian models that a forecaster or an engineer meets again and again: groups with
little data each, series that drift, lifetimes that are cut short by the end of the record, and counts. It fits them
with one workflow, checks every fit with the same diagnostics, and returns forecasts as draws, so that any score of a
probabilistic forecast can be applied to them afterwards.

### Built on

<p>
  <img alt="PyMC" src="https://img.shields.io/badge/PyMC-1e293b">
  <img alt="ArviZ" src="https://img.shields.io/badge/ArviZ-1e293b">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-1e293b?logo=numpy&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-1e293b?logo=pandas&logoColor=white">
  <img alt="SciPy" src="https://img.shields.io/badge/SciPy-1e293b?logo=scipy&logoColor=white">
  <img alt="xarray" src="https://img.shields.io/badge/xarray-1e293b">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1e293b?logo=scikitlearn&logoColor=white">
  <img alt="nutpie" src="https://img.shields.io/badge/nutpie-1e293b">
  <img alt="NumPyro" src="https://img.shields.io/badge/NumPyro-1e293b">
  <img alt="lets-plot" src="https://img.shields.io/badge/lets--plot-1e293b">
  <img alt="Great Tables" src="https://img.shields.io/badge/Great%20Tables-1e293b">
</p>

---

PyMC is the one model language. The library does not hide it: a model is an ordinary `pm.Model`, and the library adds
what every model needs around it, namely a fit with a cache and a seed, a report of the checks that decide whether the
posterior can be trusted, the closed forms that a fit must reproduce, and forecasts in one shape (draws, series,
horizon). It scores nothing itself. Interval, point, decision and probabilistic scores come from
[twiga](https://github.com/sambaiga/twiga-forecast), which the notebooks and the applications call on the draws.

---

## Quick start

Eight feeders have between 3 and 60 daily peak readings each. Partial pooling estimates every feeder mean by weighing
its own readings against the mean of all feeders, so the feeder with 3 readings moves a long way and the one with 60
hardly moves.

```bash
uv add "bayesian-modelling @ git+https://github.com/sambaiga/bayesian-modelling.git"
```

```python
import numpy as np

from bayes import pooling, workflow
from bayes.statespace import steady_state_gain


def main() -> None:
    # Eight feeders, each with a different number of daily peak readings around its own mean.
    generator = np.random.default_rng(0)
    sizes = np.array([3, 5, 8, 12, 20, 30, 45, 60])
    feeders = np.repeat(np.arange(len(sizes)), sizes)
    means = generator.normal(40.0, 4.0, len(sizes))
    peaks = generator.normal(means[feeders], 6.0)

    model = pooling.group_means_model(peaks, feeders, pooling="partial")
    idata = workflow.fit(model, seed=1, draws=500, tune=500, chains=2)
    print(workflow.convergence(idata))  # divergences, R-hat, effective sample sizes, E-BFMI

    shrunk = idata.posterior["theta"].mean(("chain", "draw")).to_numpy()
    raw = np.array([peaks[feeders == j].mean() for j in range(len(sizes))])
    print((shrunk - raw).round(2))  # how far each feeder mean moved towards the common mean
    print(np.asarray(pooling.shrinkage_weight(sizes, sigma=6.0, tau=4.0)).round(2))  # the closed form
    print(round(float(steady_state_gain(0.25)), 4))  # steady-state gain of a local level model


if __name__ == "__main__":  # the sampler starts worker processes, which a script must guard against on macOS
    main()
```

On this data the sampler reports no divergences, and the feeder means move by 3.13 and 2.96 for the two feeders with
3 and 5 readings and by less than 0.4 for each of the five feeders with 12 readings or more. The closed form, which weighs the
sample mean against the common mean by `sigma^2 / (sigma^2 + n tau^2)`, gives the weights 0.43 for 3 readings and 0.04
for 60. The tests check the sampler against that closed form.

---

## What the library offers

| Module | What it holds |
|---|---|
| `bayes.workflow` | `fit` with a cache, a seed and a choice of sampler (`pymc`, `nutpie`, `numpyro`, `blackjax`); `convergence` for divergences, R-hat, bulk and tail effective sample size and E-BFMI; `fit_variational` for a mean-field or full-rank approximation |
| `bayes.pooling` | No, complete and partial pooling as one switch; `group_means_model`, `pooled_effect` for the slope of a regression, the shrinkage weight in closed form and the draws of a new group |
| `bayes.likelihoods` | Negative binomial with exposure, zero-inflated negative binomial and right-censored lifetimes |
| `bayes.counts` | A partially pooled negative binomial model for many series, its predictive draws, and leave-future-out refits through ArviZ |
| `bayes.statespace` | Local level and local linear trend models from `pymc-extras`, with priors scaled to the series, the steady-state gain in closed form and forecasts as draws |
| `bayes.forecast` | Expanding origins, rolling refits that store their draws, and the outcomes to score them against |
| `bayes.inference` | Helpers that read a posterior and its pointwise scores the same way on ArviZ 0.x and 1.x |
| `bayes.conjugate` | The closed-form update of a regression slope with known noise, which a sampler has to agree with |
| `bayes.association` | Pearson, Spearman, Kendall and distance correlation of a seasonal onset with a predictor, with censored seasons ranked above every observed onset |
| `bayes.plot` | The figure theme, tiles, tables and the distribution and change plots used by the posts |

Two rules keep the library small. It never imports `application/`, and it holds no score that twiga provides;
`tests/test_layering.py` enforces the first.

### Measuring the samplers

`scripts/benchmark_backends.py` fits one hierarchical negative binomial model with the PyMC sampler, nutpie, PyMC through
NumPyro, plain NumPyro and mean-field variational inference, one after another. For each it records the time, the
effective sample size per second, the divergences, R-hat, the continuous ranked probability score of the held-out
counts, and the width and coverage of the 90 per cent predictive interval.

---

## Applications

The studies of the posts live in `application/` and import `bayes`; nothing in `bayes` imports them.

| Study | Question | Package |
|---|---|---|
| Battery | State of health, time to end of life and the retirement decision, on the CALCE and Severson cells | `application/battery` |
| Agriculture | Seasonal rainfall, onset of the rains and the planting decision, from CHIRPS rainfall and ocean indices | `application/agriculture` |
| Diagrams | Concept diagrams of the posts | `application/diagrams` |

The figures of a study are in its `plot/` folder, and the notebooks of the posts are in `notebook/`.

---

## Installation

```bash
uv sync                          # the locked environment, with the development tools
uv sync --extra plot             # add the figures (lets-plot, great-tables, matplotlib)
uv sync --all-extras             # add every optional part below
```

| Extra | Adds |
|---|---|
| `plot` | lets-plot, Great Tables and Matplotlib for every figure |
| `statespace` | `pymc-extras`, for `bayes.statespace` |
| `nutpie`, `numpyro` | the alternative samplers |
| `data` | h5py and pyarrow, for the data loaders of the applications |
| `application` | `twiga`, which scores the draws in the applications |
| `notebooks` | Jupyter and the packages of the post notebooks |

The core imports PyMC, ArviZ, NumPy, pandas, SciPy, xarray and scikit-learn. The model code runs with the PyMC sampler
and uses nutpie or NumPyro when they are installed.

---

## Development

```bash
make hooks        # git hooks, run by prek; settings in config/
make check        # ruff, ty, deptry, docstrings and the tests with coverage
```

- Branches start with `feature/`, `fix/`, `docs/` or `release/`; commits follow Conventional Commits; `main` takes
  pull requests only.
- Public functions have Google-style docstrings, checked at 90 per cent of each file. `config/docstring-baseline.txt`
  lists the files that predate the standard; a file leaves the list when it passes and none is added.
- A model that has a closed form is tested against it, as the pooling and state space modules are.

<details>
<summary>First-time setup in detail</summary>

1. Clone the repository and install [uv](https://docs.astral.sh/uv/getting-started/installation/).

   ```bash
   git clone https://github.com/sambaiga/bayesian-modelling.git
   cd bayesian-modelling
   ```

2. Install the locked environment with every extra.

   ```bash
   uv sync --all-extras --dev
   ```

3. Install the git hooks, which check the commit message and format and lint the code before each commit.

   ```bash
   make hooks
   ```

4. Check the installation.

   ```bash
   uv run python -c "import bayes; print('bayes imported')"
   ```

</details>

## License

Apache-2.0. See [LICENSE](LICENSE).
