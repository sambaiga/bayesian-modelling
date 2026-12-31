"""One way to fit a PyMC model and to read its diagnostics, shared by every model of the package.

The package fits its models in several places, and each place used to call the sampler with its own settings. The
single :func:`fit` keeps the choices that decide whether a posterior can be trusted in one signature: the seed, the
number of chains, the target acceptance, the sampler and whether the log likelihood is stored. :func:`convergence`
reduces a fit to the numbers that a reader checks first, namely divergent transitions, R-hat, the effective sample sizes
of the bulk and the tails, and the energy fraction of missing information (Vehtari et al., 2021, on R-hat and the
effective sample size).

PyMC is the one model language. The samplers ``nutpie``, ``numpyro`` and ``blackjax`` are alternative engines for the
same PyMC model, and each is used only when its package is installed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import arviz as az
import pymc as pm

SAMPLERS = ("pymc", "nutpie", "numpyro", "blackjax")
"""The engines that ``pm.sample`` can use for the Hamiltonian Monte Carlo sampler."""


def fit(
    model: pm.Model,
    seed: int,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.9,
    sampler: str = "pymc",
    path: Path | None = None,
    log_likelihood: bool = False,
) -> az.InferenceData:
    """Sample the posterior of a model, or read the stored samples when the same fit has been run before.

    The log likelihood is computed after sampling, because that keeps the sampler fast and gives the same values as
    storing it during sampling. It is needed for leave-one-out cross-validation and for model comparison.

    Args:
        model: The model to sample.
        seed: Seed of the sampler, recorded so that a run can be repeated.
        draws: Draws per chain after tuning.
        tune: Tuning draws per chain.
        chains: Number of chains.
        target_accept: Target acceptance rate of the sampler; a higher value takes smaller steps, which removes
            divergences.
        sampler: Engine of the sampler, one of :data:`SAMPLERS`.
        path: File of the stored samples. It is read when it exists and written after sampling when it does not; the
            settings are not compared, so remove the file when they change.
        log_likelihood: Whether to store the log likelihood of every observation.

    Returns:
        The inference data.

    Raises:
        ValueError: If the sampler is not one of :data:`SAMPLERS`.
        ImportError: If the package of the chosen sampler is not installed.
    """
    if sampler not in SAMPLERS:
        raise ValueError(f"the sampler must be one of {SAMPLERS}, not {sampler!r}")
    if path is not None and path.exists():
        return az.from_netcdf(path)
    if sampler != "pymc" and importlib.util.find_spec(sampler) is None:
        raise ImportError(f"the sampler {sampler!r} needs the package {sampler!r}; install it with the matching extra")
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=min(chains, 2),
            target_accept=target_accept,
            nuts_sampler=sampler,
            random_seed=seed,
            progressbar=False,
        )
        if log_likelihood:
            idata = pm.compute_log_likelihood(idata, model=model, progressbar=False)
    if path is not None:
        idata.to_netcdf(path)
    return idata


def fit_variational(
    model: pm.Model, seed: int, draws: int = 1000, iterations: int = 30000, method: str = "advi"
) -> az.InferenceData:
    """Fit an approximate posterior by variational inference and draw from it, as one chain of independent draws.

    Mean-field variational inference (``"advi"``) replaces the posterior by independent normal laws in the unconstrained
    space and fits them by stochastic gradient. It is fast, and it is known to understate the width of the posterior
    when the parameters are correlated, as those of a hierarchical model are (Blei, Kucukelbir and McAuliffe, 2017).
    The result has one chain, so R-hat and the effective sample size of :func:`convergence` do not apply to it: the
    draws are independent by construction and say nothing about how well the approximation matches the posterior.
    Compare the width of its predictive intervals with the sampler's instead.

    Args:
        model: The model to approximate.
        seed: Seed of the optimiser and of the draws.
        draws: Number of draws from the fitted approximation.
        iterations: Number of optimiser steps.
        method: ``"advi"`` for mean-field or ``"fullrank_advi"`` for a full covariance.

    Returns:
        The inference data, with one chain of ``draws`` draws.

    Raises:
        ValueError: If the method is not ``"advi"`` or ``"fullrank_advi"``.
    """
    if method not in ("advi", "fullrank_advi"):
        raise ValueError(f"the method must be 'advi' or 'fullrank_advi', not {method!r}")
    with model:
        approximation = pm.fit(n=iterations, method=method, random_seed=seed, progressbar=False)
    return approximation.sample(draws, random_seed=seed)


def convergence(idata: az.InferenceData) -> dict[str, float]:
    """Divergences, the worst R-hat and the smallest effective sample sizes of a fit.

    Args:
        idata: Inference data of a fitted model.

    Returns:
        Divergences, maximum R-hat, minimum bulk and tail effective sample sizes and the smallest energy fraction of
        missing information (E-BFMI) of the chains, where a value below about 0.3 signals a posterior whose tails the
        sampler explores badly.
    """
    table = az.summary(idata, kind="diagnostics")
    return {
        "divergences": int(idata.sample_stats["diverging"].sum()),
        "r_hat": float(table["r_hat"].max()),
        "ess_bulk": float(table["ess_bulk"].min()),
        "ess_tail": float(table["ess_tail"].min()),
        "bfmi_min": float(az.bfmi(idata)["energy"].min()),
    }
