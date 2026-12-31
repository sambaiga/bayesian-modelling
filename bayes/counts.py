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

from arviz_stats import SamplingWrapper
import numpy as np
import pandas as pd
import pymc as pm
from scipy import stats
import xarray as xr

from bayes import workflow
from bayes.likelihoods import negative_binomial
from bayes.pooling import POOLING


def pooled_count_model(counts: np.ndarray, exposure: np.ndarray | float = 1.0, pooling: str = "partial") -> pm.Model:
    """Negative binomial model of the counts of several series, with the rate of each series pooled as chosen.

    Args:
        counts: Counts with one row for each period and one column for each series.
        exposure: Exposure of each count, positive: one number, or an array of the shape of ``counts``.
        pooling: ``"none"`` (each series alone), ``"complete"`` (one rate for all) or ``"partial"``.

    Returns:
        The PyMC model, with the coordinates ``time`` and ``series`` and the variables ``mu``, ``tau`` (partial pooling
        only), ``log_rate`` of each series and ``dispersion``.

    Raises:
        ValueError: If the pooling is unknown, the counts are not a two-dimensional array of non-negative integers or
            the exposure does not fit.
    """
    if pooling not in POOLING:
        raise ValueError(f"the pooling must be one of {POOLING}, not {pooling!r}")
    counts = np.asarray(counts)
    if counts.ndim != 2 or np.any(counts < 0) or not np.all(counts == np.floor(counts)):
        raise ValueError("the counts must be a two-dimensional array of non-negative integers")
    periods, series = counts.shape
    exposure = np.broadcast_to(np.asarray(exposure, dtype=float), counts.shape)
    centre = float(np.log(max(counts.sum() / exposure.sum(), 1e-3)))
    with pm.Model(coords={"time": np.arange(periods), "series": np.arange(series)}) as model:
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
            dims=("time", "series"),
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


def count_log_likelihood(posterior: xr.Dataset, counts: np.ndarray, exposure: np.ndarray | float = 1.0) -> xr.DataArray:
    """Log likelihood of each period of counts for every posterior draw, summed over the series.

    The leave-future-out score of ArviZ needs one term for each time point. The series of one period are scored
    together, because a forecaster of all series is judged on all of them.

    Args:
        posterior: The ``posterior`` group of a fit of :func:`pooled_count_model`.
        counts: Counts with one row for each period and one column for each series.
        exposure: Exposure of each count, positive: one number, or an array of the shape of ``counts``. It must be the
            exposure that the model was fitted with, or the scores are not those of the fitted model.

    Returns:
        Array with the dimensions ``chain``, ``draw`` and ``time``.
    """
    counts = np.asarray(counts)
    exposure = np.broadcast_to(np.asarray(exposure, dtype=float), counts.shape)
    log_rate = posterior["log_rate"].transpose("chain", "draw", "series").to_numpy()
    dispersion = posterior["dispersion"].transpose("chain", "draw").to_numpy()[:, :, None, None]
    mean = np.exp(log_rate)[:, :, None, :] * exposure[None, None]
    terms = stats.nbinom.logpmf(counts[None, None], dispersion, dispersion / (dispersion + mean))
    return xr.DataArray(
        terms.sum(axis=-1),
        dims=("chain", "draw", "time"),
        coords={"chain": posterior["chain"], "draw": posterior["draw"], "time": np.arange(counts.shape[0])},
    )


class CountRefits(SamplingWrapper):
    """Refits of :func:`pooled_count_model` on the periods before a forecast origin, for leave-future-out scores.

    Pass an instance as ``wrapper`` to :func:`arviz_stats.lfo_cv`, with an inference data whose ``log_likelihood`` group
    holds ``counts`` from :func:`count_log_likelihood`.

    Args:
        counts: All counts, with one row for each period and one column for each series.
        exposure: Exposure of each count, one number or an array of the shape of ``counts``; the refits use the rows
            before the forecast origin and the scores use the rows after it.
        pooling: The pooling of the model, as in :func:`pooled_count_model`.
        seed: Seed of every refit.
        sampler_settings: Keyword arguments of :func:`bayes.workflow.fit`, such as ``draws`` and ``tune``.
    """

    def __init__(
        self,
        counts: np.ndarray,
        exposure: np.ndarray | float = 1.0,
        pooling: str = "partial",
        seed: int = 0,
        **sampler_settings,
    ) -> None:
        super().__init__(model=None)
        self.counts = np.asarray(counts)
        self.exposure = np.broadcast_to(np.asarray(exposure, dtype=float), self.counts.shape)
        self.pooling = pooling
        self.seed = seed
        self.sampler_settings = sampler_settings

    def sel_observations(self, idx):
        """The counts and exposure before the excluded periods, and those of the excluded periods.

        Args:
            idx: Indices of the periods to leave out.

        Returns:
            The training pair and the excluded pair, each of the counts and their exposure.
        """
        keep = np.ones(self.counts.shape[0], dtype=bool)
        keep[np.asarray(idx)] = False
        excluded = np.asarray(idx)
        return (self.counts[keep], self.exposure[keep]), (self.counts[excluded], self.exposure[excluded])

    def sample(self, modified_observed_data):
        """Fit the model on the training counts.

        Args:
            modified_observed_data: The training counts and their exposure.

        Returns:
            The inference data of the fit.
        """
        training, exposure = modified_observed_data
        model = pooled_count_model(training, exposure, pooling=self.pooling)
        return workflow.fit(model, seed=self.seed, **self.sampler_settings)

    def get_inference_data(self, fitted_model):
        """The fit already is an inference data.

        Args:
            fitted_model: Output of :meth:`sample`.

        Returns:
            The same object.
        """
        return fitted_model

    def log_likelihood__i(self, excluded_obs, idata__i):
        """Log likelihood of the excluded periods under the posterior of a refit.

        Args:
            excluded_obs: The excluded counts and their exposure.
            idata__i: The inference data of the refit.

        Returns:
            Array with the dimensions ``chain``, ``draw`` and ``time``.
        """
        excluded, exposure = excluded_obs
        return count_log_likelihood(idata__i.posterior, excluded, exposure)
