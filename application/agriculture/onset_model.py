"""Bayesian survival regression of the onset of the rains on the pre-season dipole index, for several regions.

The time from 1 November to the onset is Weibull. The logarithm of its scale is a line in the standardised index, so a
negative slope means that a positive dipole brings the rains earlier, by the same proportion in every season. A season
without an onset in the search window is right-censored: it enters through the survival function at the end of the
window and not through the density, which is what keeps the late seasons in the sample. The levels of pooling are those
of :mod:`application.agriculture.model`: the intercepts and the slopes of the regions are drawn from common
distributions, with
the offsets sampled non-centred, and the regions of one season may share a season effect, because they share the ocean.

Times are counted in units of ``SCALE`` days, which keeps the parameters near one for the sampler.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pymc as pm
from scipy.optimize import minimize
from scipy.stats import weibull_min

from application.agriculture.indices import standardise
from application.agriculture.onset import WINDOW_DAYS
from bayes.inference import dataset

SCALE = 50.0  # days in one unit of time
POOLING = ("partial", "complete", "none")
PRIORS = {
    "Physical": (-0.15, 0.15),  # a positive dipole brings the rains earlier, by a modest share of the onset day
    "Weak": (0.0, 0.5),  # no sign, and wide enough for a change of half the onset day in one standard deviation
}


def prepare(train: pd.DataFrame, test: pd.DataFrame | None = None) -> dict[str, Any]:
    """Order the records by region and season and standardise the index with the training seasons only.

    Args:
        train: Rows with ``region``, ``season``, ``time`` (days elapsed), ``event`` and ``dmi``, one for each region and
            season; the index is one value for each season.
        test: Rows of held-out seasons with the same columns, standardised with the statistics of ``train``; ``None``
            for no test rows.

    Returns:
        ``regions``, ``seasons`` and, for the training rows, ``region`` and ``season`` (integer codes), ``x`` (the
        standardised index), ``time`` (days elapsed) and ``event``; with test rows also ``test_region``, ``test_x``,
        ``test_time`` and ``test_event``.

    Raises:
        ValueError: If a region has fewer than three training seasons, if a season has two different values of the
            index, or if a test region is not in the training data.
    """
    ordered = train.sort_values(["region", "season"]).reset_index(drop=True)
    regions = sorted(ordered["region"].unique())
    counts = ordered.groupby("region").size()
    if (counts < 3).any():
        raise ValueError(f"region {counts[counts < 3].index[0]} has fewer than three training seasons")
    if (ordered.groupby("season")["dmi"].nunique() > 1).any():
        raise ValueError("a season must have one value of the index for every region")
    per_season = ordered.drop_duplicates("season")["dmi"].to_numpy(float)
    seasons = sorted(ordered["season"].unique())
    region_code = {name: number for number, name in enumerate(regions)}
    out: dict[str, Any] = {
        "regions": regions,
        "seasons": seasons,
        "region": ordered["region"].map(region_code).to_numpy(),
        "season": ordered["season"].map({season: number for number, season in enumerate(seasons)}).to_numpy(),
        "x": standardise(ordered["dmi"].to_numpy(float), per_season),
        "time": ordered["time"].to_numpy(float),
        "event": ordered["event"].to_numpy(bool),
    }
    if test is not None:
        if not set(test["region"]) <= set(regions):
            raise ValueError("a test region is not in the training data")
        out["test_region"] = test["region"].map(region_code).to_numpy()
        out["test_x"] = standardise(test["dmi"].to_numpy(float), per_season)
        out["test_time"] = test["time"].to_numpy(float)
        out["test_event"] = test["event"].to_numpy(bool)
    return out


def confirmed_pairs(frame: pd.DataFrame, region: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The standardised index and the log onset day of the confirmed onsets, each centred within its region.

    The index is standardised with the mean and standard deviation of the seasons, as :func:`prepare` does, and then
    both columns are centred within each region, which removes the level of the region and leaves the slope of a line
    through the origin, in log days for one standard deviation of the index. Seasons without an onset are left out,
    which is the shortcut that the censored model improves on.

    Args:
        frame: Rows with ``region``, ``season``, ``time``, ``event`` and ``dmi``, one for each region and season.
        region: Keep one region, or ``None`` for all.

    Returns:
        The centred index and the centred log onset day of the rows with an onset.

    Raises:
        ValueError: If the region is not in the frame or has no confirmed onset.
    """
    per_season = frame.drop_duplicates("season")["dmi"].to_numpy(float)
    rows = frame.assign(
        x=standardise(frame["dmi"].to_numpy(float), per_season), y=np.log(frame["time"].to_numpy(float))
    )
    rows = rows[rows["event"]]
    if region is not None:
        if region not in set(frame["region"]):
            raise ValueError(f"region {region} is not in the frame")
        rows = rows[rows["region"] == region]
    if rows.empty:
        raise ValueError("no confirmed onset to use")
    centred = rows[["x", "y"]] - rows.groupby("region")[["x", "y"]].transform("mean")
    return centred["x"].to_numpy(), centred["y"].to_numpy()


def onset_model(
    data: dict,
    pooling: str = "partial",
    prior: tuple[float, float] = PRIORS["Physical"],
    shared_season: bool = False,
    region_shape: bool = False,
) -> pm.Model:
    """The Weibull regression of the time to onset on the standardised index, with a slope for each region.

    Args:
        data: The output of :func:`prepare`.
        pooling: ``"partial"``, ``"complete"`` or ``"none"`` for the slopes.
        prior: Mean and standard deviation of the normal prior of the slope, or of its mean under partial pooling.
        shared_season: Whether to add an effect on the log scale that the regions of a season share.
        region_shape: Whether each region has its own Weibull shape, drawn from a common distribution, instead of one
            shape for all regions. The other functions of this module read a fit with one shape; the variant is for
            comparing the two by leave-one-out.

    Returns:
        The PyMC model with the times attached, censored where no onset was seen.

    Raises:
        ValueError: If ``pooling`` is not one of ``POOLING``.
    """
    if pooling not in POOLING:
        raise ValueError(f"pooling must be one of {POOLING}, got {pooling!r}")
    region = np.asarray(data["region"])
    time = np.asarray(data["time"], dtype=float) / SCALE
    upper = np.where(np.asarray(data["event"], dtype=bool), np.inf, time)  # a record at its upper bound is censored
    coords = {"region": data["regions"], "obs": np.arange(region.size), "season": data["seasons"]}
    with pm.Model(coords=coords) as model:
        region_index = pm.Data("region_index", region, dims="obs")
        index = pm.Data("index", np.asarray(data["x"], dtype=float), dims="obs")
        season_index = pm.Data("season_index", np.asarray(data["season"]), dims="obs")
        upper_bound = pm.Data("upper_bound", upper, dims="obs")
        if region_shape:
            shape_level = pm.Normal("shape_level", np.log(2.5), 0.3)
            shape_spread = pm.HalfNormal("shape_spread", 0.3)
            shape_offset = pm.Normal("shape_offset", 0.0, 1.0, dims="region")
            shape = pm.Deterministic("shape", pm.math.exp(shape_level + shape_spread * shape_offset), dims="region")
        else:
            shape = pm.LogNormal("shape", np.log(2.5), 0.4)
        level = pm.Normal("level", np.log(0.8), 0.5)
        level_spread = pm.HalfNormal("level_spread", 0.3)
        level_offset = pm.Normal("level_offset", 0.0, 1.0, dims="region")
        intercept = pm.Deterministic("intercept", level + level_spread * level_offset, dims="region")
        if pooling == "partial":
            centre = pm.Normal("centre", *prior)
            spread = pm.HalfNormal("spread", 0.15)
            offset = pm.Normal("offset", 0.0, 1.0, dims="region")
            slope = pm.Deterministic("slope", centre + spread * offset, dims="region")
        elif pooling == "complete":
            common = pm.Normal("common", *prior)
            slope = pm.Deterministic("slope", common + pm.math.zeros(len(data["regions"])), dims="region")
        else:
            slope = pm.Normal("slope", *prior, dims="region")
        log_scale = intercept[region_index] + slope[region_index] * index
        if shared_season:
            season_scale = pm.HalfNormal("season_scale", 0.3)
            season_offset = pm.Normal("season_offset", 0.0, 1.0, dims="season")
            log_scale = log_scale + season_scale * season_offset[season_index]
        pm.Censored(
            "time",
            pm.Weibull.dist(alpha=shape[region_index] if region_shape else shape, beta=pm.math.exp(log_scale)),
            lower=None,
            upper=upper_bound,
            observed=time,
            dims="obs",
        )
    return model


def _common_shape(posterior) -> np.ndarray:
    """The shape of a fit with one shape for all regions, one value for each sample.

    Raises:
        ValueError: If the fit has a shape for each region.
    """
    if "region" in posterior["shape"].dims:
        raise ValueError("the fit has a shape for each region; this function reads a fit with one shape")
    return posterior["shape"].to_numpy()


def predictive(
    idata,
    region: np.ndarray,
    x: np.ndarray,
    generator: np.random.Generator,
    draws: int = 1000,
    season: np.ndarray | None = None,
) -> np.ndarray:
    """Draws of the time to onset of new seasons, in days from 1 November, from the posterior predictive distribution.

    The draws are not censored: a draw beyond the search window is a season in which the onset would come after it.
    With a shared season effect one effect is drawn for each posterior sample and shared by the columns that belong to
    the same season. Without ``season`` every column belongs to one new season, so the columns are its regions; with
    ``season`` the effect is drawn for each distinct value, which is what a simulation of many seasons needs.

    Args:
        idata: A fit of :func:`onset_model`.
        region: Region index of each new forecast.
        x: Standardised index of each new forecast.
        generator: Source of the random draws.
        draws: Number of draws.
        season: Season of each new forecast, any labels; columns with the same label share one season effect. ``None``
            puts every column in one season.

    Returns:
        An array of shape ``(draws, len(x))`` in days elapsed since 1 November.
    """
    posterior = dataset(idata).stack(sample=("chain", "draw"))
    pick = generator.choice(posterior.sizes["sample"], size=draws, replace=posterior.sizes["sample"] < draws)
    intercept = posterior["intercept"].transpose("sample", "region").to_numpy()[pick]
    slope = posterior["slope"].transpose("sample", "region").to_numpy()[pick]
    shape = _common_shape(posterior)[pick][:, None]
    region, x = np.asarray(region), np.asarray(x, dtype=float)
    log_scale = intercept[:, region] + slope[:, region] * x[None, :]
    if "season_scale" in posterior:
        labels = (
            np.zeros(x.size, dtype=int) if season is None else np.unique(np.asarray(season), return_inverse=True)[1]
        )
        effects = generator.standard_normal((draws, int(labels.max()) + 1 if labels.size else 1))
        log_scale = log_scale + posterior["season_scale"].to_numpy()[pick][:, None] * effects[:, labels]
    return SCALE * np.exp(log_scale) * generator.weibull(shape, size=log_scale.shape)


def prior_times(data: dict, pooling: str, prior: tuple[float, float], draws: int = 2000, seed: int = 0) -> np.ndarray:
    """Onset times that a prior implies for a season of average index, for a prior predictive check.

    Args:
        data: The output of :func:`prepare`.
        pooling: The level of pooling of the model.
        prior: Mean and standard deviation of the prior of the slope.
        draws: Number of draws.
        seed: Seed of the draws.

    Returns:
        An array of shape ``(draws, regions)`` in days since 1 November, for a standardised index of zero.
    """
    with onset_model(data, pooling, prior):
        drawn = dataset(pm.sample_prior_predictive(draws, random_seed=seed), "prior")
    generator = np.random.default_rng(seed)
    count = len(data["regions"])
    scale = np.exp(drawn["intercept"].to_numpy().reshape(-1, count))
    shape = drawn["shape"].to_numpy().reshape(-1, 1)
    return SCALE * scale * generator.weibull(shape, size=scale.shape)


def days_per_deviation(idata) -> np.ndarray:
    """The change of the median onset day for one standard deviation more of the index, for each region.

    The median of a Weibull time is ``scale * ln(2) ** (1 / shape)``, so a slope ``b`` on the log scale multiplies it by
    ``exp(b)`` for one standard deviation. The change is taken from a season of average index.

    Args:
        idata: A fit of :func:`onset_model`.

    Returns:
        An array of shape ``(samples, regions)`` in days; negative when a positive dipole brings the rains earlier.
    """
    posterior = dataset(idata).stack(sample=("chain", "draw"))
    intercept = posterior["intercept"].transpose("sample", "region").to_numpy()
    slope = posterior["slope"].transpose("sample", "region").to_numpy()
    shape = _common_shape(posterior)[:, None]
    median = SCALE * np.exp(intercept) * np.log(2.0) ** (1.0 / shape)
    return median * (np.exp(slope) - 1.0)


def season_bootstrap_slope(data: dict, draws: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """The common slope by maximum likelihood, with a 90% interval from resampling whole seasons.

    The regions of a season share the ocean, so the records of one season are resampled together. The model is the
    Weibull regression of :func:`onset_model` with an intercept for each region, one slope for all regions and one
    shape, fitted by maximum likelihood with the censored seasons entering through the survival function.

    Args:
        data: The output of :func:`prepare`.
        draws: Number of resamples.
        seed: Seed of the resampling.

    Returns:
        The slope in the full sample and the 5% and 95% quantiles over the resamples, on the log scale.
    """
    region = np.asarray(data["region"])
    season = np.asarray(data["season"])
    x = np.asarray(data["x"], dtype=float)
    time = np.asarray(data["time"], dtype=float) / SCALE
    event = np.asarray(data["event"], dtype=bool)
    count = len(data["regions"])

    def fit(rows: np.ndarray) -> float:
        """Maximum likelihood slope of the records in ``rows``."""

        def negative(params: np.ndarray) -> float:
            shape, level, slope = np.exp(params[0]), params[1 : 1 + count], params[1 + count]
            scale = np.exp(level[region[rows]] + slope * x[rows])
            seen = event[rows]
            density = weibull_min.logpdf(time[rows], shape, scale=scale)
            survival = weibull_min.logsf(time[rows], shape, scale=scale)
            return float(-np.where(seen, density, survival).sum())

        start = np.r_[np.log(2.5), np.full(count, np.log(0.8)), -0.1]
        return float(minimize(negative, start, method="BFGS").x[1 + count])

    everything = np.arange(region.size)
    estimate = fit(everything)
    members = {code: np.flatnonzero(season == code) for code in np.unique(season)}
    generator = np.random.default_rng(seed)
    codes = np.array(list(members))
    slopes = np.array(
        [fit(np.concatenate([members[code] for code in generator.choice(codes, codes.size)])) for _ in range(draws)]
    )
    low, high = np.percentile(slopes, [5, 95])
    return estimate, float(low), float(high)


def drop_censored(data: dict) -> dict:
    """The records without the seasons in which no onset came, for showing what dropping them does to a fit.

    Args:
        data: The output of :func:`prepare`.

    Returns:
        A copy that keeps only the records with an onset; ``regions`` and ``seasons`` are kept whole.
    """
    keep = np.asarray(data["event"], dtype=bool)
    rows = ("region", "season", "x", "time", "event")
    return {**data, **{name: np.asarray(data[name])[keep] for name in rows}}


def treat_as_onsets(data: dict) -> dict:
    """The records with every censored season read as an onset on the last day of the window.

    This is the other common shortcut, and it is wrong in the opposite direction from dropping the seasons: it says
    that the onset came when the window closed, whereas it is only known to come later.

    Args:
        data: The output of :func:`prepare`.

    Returns:
        A copy in which every record has an onset.
    """
    return {**data, "event": np.ones(len(data["event"]), dtype=bool)}


def median_curve(idata, regions: list[str], x: np.ndarray) -> pd.DataFrame:
    """The posterior mean of the median onset day of each region over a grid of the standardised index.

    Args:
        idata: A fit of :func:`onset_model`.
        regions: The regions in the order of the model.
        x: Values of the standardised index.

    Returns:
        Rows with ``region``, ``x`` and ``median`` in days from 1 November.
    """
    posterior = dataset(idata).stack(sample=("chain", "draw"))
    intercept = posterior["intercept"].transpose("sample", "region").to_numpy()[:, :, None]
    slope = posterior["slope"].transpose("sample", "region").to_numpy()[:, :, None]
    shape = _common_shape(posterior)[:, None, None]
    medians = SCALE * np.exp(intercept + slope * np.asarray(x, dtype=float)[None, None, :]) * np.log(2.0) ** (1 / shape)
    mean = medians.mean(axis=0)
    return pd.DataFrame(
        {
            "region": np.repeat(regions, len(x)),
            "x": np.tile(np.asarray(x, dtype=float), len(regions)),
            "median": mean.ravel(),
        }
    )


def residual_correlation(data: dict) -> float:
    """The mean correlation between the residuals of different regions after one common slope on the index.

    Only the records with an onset are used, since a censored time has no residual. The log time of each region is
    standardised, regressed on the index with one slope through the origin, and the residuals of each pair of regions
    are correlated over the seasons in which both have an onset, for the pairs with at least ten such seasons.

    Args:
        data: The output of :func:`prepare`.

    Returns:
        The mean correlation over the pairs of regions.

    Raises:
        ValueError: If no pair of regions has ten seasons in common.
    """
    keep = np.asarray(data["event"], dtype=bool)
    frame = pd.DataFrame(
        {
            "region": np.asarray(data["region"])[keep],
            "season": np.asarray(data["season"])[keep],
            "x": np.asarray(data["x"], dtype=float)[keep],
            "log_time": np.log(np.asarray(data["time"], dtype=float)[keep]),
        }
    )
    frame["z"] = frame.groupby("region")["log_time"].transform(lambda values: (values - values.mean()) / values.std())
    slope = float((frame["x"] * frame["z"]).sum() / (frame["x"] ** 2).sum())
    frame["residual"] = frame["z"] - slope * frame["x"]
    correlations = frame.pivot(index="season", columns="region", values="residual").corr(min_periods=10).to_numpy()
    pairs = correlations[np.triu_indices_from(correlations, 1)]
    if np.isnan(pairs).all():
        raise ValueError("no pair of regions has ten seasons in common")
    return float(np.nanmean(pairs))


def implied_correlation(idata) -> np.ndarray:
    """The correlation between the log onset times of two regions in one season that a shared season effect implies.

    The log of a Weibull time has variance ``pi ** 2 / (6 * shape ** 2)``, and two regions of a season share the
    variance ``season_scale ** 2`` of the season effect, so that their log times correlate at ``season_scale ** 2 /
    (season_scale ** 2 + pi ** 2 / (6 * shape ** 2))`` once the index is taken out.

    Args:
        idata: A fit of :func:`onset_model` with ``shared_season``.

    Returns:
        The implied correlation for each posterior sample.

    Raises:
        ValueError: If the fit has no shared season effect.
    """
    posterior = dataset(idata).stack(sample=("chain", "draw"))
    if "season_scale" not in posterior:
        raise ValueError("the fit has no shared season effect")
    shared = posterior["season_scale"].to_numpy() ** 2
    own = np.pi**2 / (6.0 * _common_shape(posterior) ** 2)
    return shared / (shared + own)


def _simulated_counts(idata, data: dict, generator: np.random.Generator, draws: int) -> np.ndarray:
    """The number of seasons without an onset in each region in simulated data sets, shape ``(draws, regions)``."""
    simulated = predictive(idata, data["region"], data["x"], generator, draws, data["season"]) > WINDOW_DAYS
    region = np.asarray(data["region"])
    return np.stack([simulated[:, region == code].sum(axis=1) for code in range(len(data["regions"]))], axis=1)


def _observed_counts(data: dict) -> np.ndarray:
    """The number of seasons without an onset in each region of the record."""
    region = np.asarray(data["region"])
    missed = ~np.asarray(data["event"], dtype=bool)
    return np.array([int(missed[region == code].sum()) for code in range(len(data["regions"]))])


def censored_counts(idata, data: dict, generator: np.random.Generator, draws: int = 1000) -> pd.DataFrame:
    """The number of seasons without an onset in each region, observed and predicted, as a posterior predictive check.

    Each record is simulated from the fitted model at its own index, with a season effect for each season, and a
    simulated time beyond the window counts as a season without an onset. A model that cannot reproduce how often the
    rains fail to start would put the probability of a late onset in the wrong place, which the planting decision uses.

    Args:
        idata: A fit of :func:`onset_model` with one shape.
        data: The output of :func:`prepare`, whose records the fit was made to.
        generator: Source of the random draws.
        draws: Number of simulated data sets.

    Returns:
        Rows with ``region``, ``observed``, and the ``lower``, ``median`` and ``upper`` of the simulated count: the 5%
        quantile, the median and the 95% quantile over the simulated data sets.
    """
    counts = _simulated_counts(idata, data, generator, draws)
    low, middle, high = np.percentile(counts, [5, 50, 95], axis=0)
    return pd.DataFrame(
        {
            "region": data["regions"],
            "observed": _observed_counts(data),
            "lower": low.astype(float),
            "median": middle.astype(float),
            "upper": high.astype(float),
        }
    )


def censored_distribution(idata, data: dict, generator: np.random.Generator, draws: int = 1000) -> pd.DataFrame:
    """The distribution of the simulated number of seasons without an onset in each region, with the observed number.

    Args:
        idata: A fit of :func:`onset_model` with one shape.
        data: The output of :func:`prepare`, whose records the fit was made to.
        generator: Source of the random draws.
        draws: Number of simulated data sets.

    Returns:
        Rows with ``region``, ``count`` (every integer from 0 to the largest simulated or observed count of the
        region), ``probability`` (the share of the simulated data sets with that count) and ``observed``.
    """
    counts = _simulated_counts(idata, data, generator, draws)
    observed = _observed_counts(data)
    rows: list[dict[str, Any]] = []
    for code, name in enumerate(data["regions"]):
        top = int(max(counts[:, code].max(), observed[code]))
        shares = np.bincount(counts[:, code], minlength=top + 1)[: top + 1] / draws
        rows.extend(
            {"region": name, "count": value, "probability": float(share), "observed": int(observed[code])}
            for value, share in enumerate(shares)
        )
    return pd.DataFrame(rows)
