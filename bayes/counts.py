"""Counts of many related series with a rate for each series that is partly pooled, and draws of future counts.

Sales of the items of a shop, faults of the transformers of a network or arrivals at the charging points of a site are
counts of a few events per period, with some series that are long and many that are short. The model gives series
``i`` a rate ``exp(mu + tau * z_i)`` per unit of exposure, with ``z_i`` standard normal, so that a series with few
periods is drawn towards the common rate ``exp(mu)`` and a series with many keeps its own (see :mod:`bayes.pooling`
for the weight of the pull). The counts are negative binomial, with the mean that
:func:`bayes.likelihoods.negative_binomial` fixes and one dispersion for all series.

The model has a level and no trend or season: it is the cost reference of the comparison of the samplers, and the
baseline that a state space model has to beat. :func:`predictive_draws` returns draws of future counts as an array,
which a notebook scores with the scores of twiga.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm

from bayes.likelihoods import negative_binomial
from bayes.pooling import POOLING


def pooled_count_model(counts: np.ndarray, exposure: np.ndarray | float = 1.0, pooling: str = "partial") -> pm.Model:
    """Negative binomial model of the counts of several series, with the rate of each series pooled as chosen.

    Args:
        counts: Counts with one row for each period and one column for each series.
        exposure: Exposure of each count, positive: one number, or an array of the shape of ``counts``.
        pooling: ``"none"`` (each series alone), ``"complete"`` (one rate for all) or ``"partial"``.

    Returns:
        The PyMC model, with the coordinate ``series`` and the variables ``mu``, ``tau`` (partial pooling only),
        ``log_rate`` of each series and ``dispersion``.

    Raises:
        ValueError: If the pooling is unknown, the counts are not a two-dimensional array of non-negative integers or
            the exposure does not fit.
    """
    if pooling not in POOLING:
        raise ValueError(f"the pooling must be one of {POOLING}, not {pooling!r}")
    counts = np.asarray(counts)
    if counts.ndim != 2 or np.any(counts < 0) or not np.all(counts == np.floor(counts)):
        raise ValueError("the counts must be a two-dimensional array of non-negative integers")
    series = counts.shape[1]
    exposure = np.broadcast_to(np.asarray(exposure, dtype=float), counts.shape)
    centre = float(np.log(max(counts.sum() / exposure.sum(), 1e-3)))
    with pm.Model(coords={"series": np.arange(series)}) as model:
        mu = pm.Normal("mu", centre, 1.5)
        dispersion = pm.Gamma("dispersion", 2.0, 0.5)
        if pooling == "partial":
            tau = pm.HalfNormal("tau", 1.0)
            offset = pm.Normal("offset", 0.0, 1.0, dims="series")
            log_rate = pm.Deterministic("log_rate", mu + tau * offset, dims="series")
        elif pooling == "complete":
            log_rate = pm.Deterministic("log_rate", mu + pm.math.zeros(series), dims="series")
        else:
            log_rate = pm.Normal("log_rate", centre, 3.0, dims="series")
        negative_binomial(
            "counts",
            pm.math.exp(log_rate)[None, :],
            dispersion,
            exposure=exposure,
            observed=counts,
        )
    return model


def predictive_draws(idata, periods: int, generator: np.random.Generator, exposure: float = 1.0) -> np.ndarray:
    """Draws of future counts of every series, one path for each posterior draw.

    A count is a Poisson draw whose rate is gamma distributed around the mean, which is the negative binomial with the
    parameters of the model.

    Args:
        idata: Inference data of a fit of :func:`pooled_count_model`.
        periods: Number of future periods.
        generator: Source of the random draws.
        exposure: Exposure of a future period.

    Returns:
        Array with the shape ``(draws, series, periods)``, where ``draws`` is the number of chains times draws.
    """
    posterior = idata.posterior
    log_rate = posterior["log_rate"].stack(sample=("chain", "draw")).transpose("sample", "series").to_numpy()
    dispersion = posterior["dispersion"].stack(sample=("chain", "draw")).to_numpy()
    mean = np.exp(log_rate)[:, :, None] * exposure * np.ones((1, 1, periods))
    shape = dispersion[:, None, None]
    rate = generator.gamma(shape, mean / shape)
    return generator.poisson(rate)


def simulate_counts(
    series: int,
    periods: int,
    generator: np.random.Generator,
    mu: float = 1.0,
    tau: float = 0.8,
    dispersion: float = 3.0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Counts of series with known rates, for tests and for the measurement of the samplers.

    Args:
        series: Number of series.
        periods: Number of periods of each series.
        generator: Source of the random draws.
        mu: Log of the common rate.
        tau: Spread of the log rates of the series.
        dispersion: Dispersion of the negative binomial.

    Returns:
        The counts with the shape ``(periods, series)`` and a table of the true ``log_rate`` of each series.
    """
    log_rate = mu + tau * generator.standard_normal(series)
    mean = np.exp(log_rate)[None, :] * np.ones((periods, 1))
    counts = generator.poisson(generator.gamma(dispersion, mean / dispersion))
    return counts, pd.DataFrame({"series": np.arange(series), "log_rate": log_rate})
