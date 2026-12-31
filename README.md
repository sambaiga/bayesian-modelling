# bayesian-modelling

Bayesian modelling with [PyMC](https://www.pymc.io) 6 and [ArviZ](https://python.arviz.org) 1: a sampling workflow with
checks, hierarchical models with partial pooling, survival and censoring, scores of probabilistic forecasts, and the
studies of the posts (battery end of life, agriculture and climate). The library is the package `bayes`; the studies are in
`application/` and import it.

## Install

```bash
uv sync                          # the locked environment, with the development tools
uv sync --extra plot             # add the figures of the posts (lets-plot, great-tables, matplotlib)
uv sync --all-extras             # add the data loaders, the scores of twiga used by the applications and the notebooks
make hooks                       # git hooks, run by prek; settings in config/
make check                       # ruff, ty, deptry, docstrings and the tests
```

The core imports PyMC, ArviZ, NumPy, pandas, SciPy, xarray and scikit-learn. Everything that draws a figure needs
the `plot` extra. The model code runs with the PyMC sampler and with nutpie or NumPyro when they are installed.

## Layout

- `bayes/`: the library: workflow, pooling, likelihoods, state space and rolling forecasts, posterior checks and
  the figure theme. It imports nothing from `application/`, and it holds no score that twiga provides (interval,
  point and decision scores come from `twiga.core.metrics`); `tests/test_layering.py` enforces the first rule.
- `application/`: the studies of the posts, each importing `bayes`: `battery/` (state of health, time to end of life,
  retirement decisions, CALCE and Severson data), `agriculture/` (seasonal rainfall, onset of the rains, planting
  decision) and `diagrams/` (concept diagrams). Figures of a study are in its `plot/` folder.
- `tests/`: one test file per module.
- `config/`: the hook settings and the baselines of the checks (`docstring-baseline.txt` lists the files that predate
  the docstring standard; a file leaves the list when it passes, none is added).
- `notebook/`: the notebooks of the posts, stripped of outputs on commit.
- `.claude/CLAUDE.md`: the working rules.

Branches start with `feature/`, `fix/`, `docs/` or `release/`; commits follow Conventional Commits; `main` takes
pull requests only.

<details>
<summary>First-time setup in detail</summary>

### Setting up the project

Follow these steps to quickly install all dependencies and set up the working environment.

1. **Clone the repository**:

  ```bash
   git clone https://github.com/sambaiga/bayesian-modelling.git
  ```

2. **Install** [uv](https://docs.astral.sh/uv/getting-started/installation/) (if not already installed):

  ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. **Create and activate the virtual environment**

  ```bash
    # Create the environment in .venv
    uv venv --python 3.12
  ```

  ```bash
    # Activate the environment # macOS/Linux
    source .venv/bin/activate
  ```

  OR

  ```bash
     .venv\Scripts\activate     #Windows PowerShell
  ```

4. **Install all dependencies**

This command reads the ``pyproject.toml`` file and installs all required packages (main, dev, test, etc.).

 ```bash
    uv sync --all-extras --dev
 ```

5. **Install the project in editable mode**.
   This is crucial for development and ensures you can import your local ark package (e.g., in Jupyter notebooks).

    ```bash
        uv pip install -e .
    ```

6. **Initialize the git hooks**
This sets up hooks that check the commit message and format and lint the code before each commit; prek runs the
file `config/pre-commit.yaml`.

    ```bash
    make hooks
    ```

7. **Enable nbdime** for improved Jupyter Notebook version diffs

 ```bash
 uv run nbdime config-git --enable --global
```

8. **Install git-cliff (for changelog)**
   If you want to maintain an automated changelog:
   If you want to maintain an automated changelog:

  ```bash
    # macOS
    brew install git-cliff

    # Linux
    curl -LsSf https://github.com/orhun/git-cliff/releases/latest/download/git-cliff-install.sh | sh

    # Windows (PowerShell)
    winget install -e --id gitcliff.gitcliff
    # or
    iwr https://github.com/orhun/git-cliff/releases/latest/download/git-cliff-install.ps1 -useb | iex

    # Any OS (if you have Rust/Cargo)
    cargo install git-cliff
  ```

9. **Verify everything works**

  ```bash  
  uv run python -c "import bayes; print('Bayes imported successfully!')"
  ```

</details>
