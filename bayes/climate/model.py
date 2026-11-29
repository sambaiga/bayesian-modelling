"""Bayesian regression of the seasonal rainfall total on the pre-season dipole index, for several regions.

Both variables are standardised, so that the slope of a region is its correlation with the index in the sample and the
prior of a slope can be stated without units. The three levels of pooling are those of ``bayes.regression``: one slope
for all regions (``complete``), one for each region (``none``) and a slope for each region drawn from a common
distribution (``partial``, with the offsets sampled non-centred so that the sampler does not meet a funnel).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pymc as pm

from bayes.climate.indices import standardise
from bayes.inference import dataset

POOLING = ("partial", "complete", "none")
PRIORS = {
    "Physical": (0.3, 0.3),  # a modest positive correlation, with room for none and for a strong one
    "Weak": (0.0, 1.0),  # no sign, and wide enough for any correlation
}


def prepare(train: pd.DataFrame, test: pd.DataFrame | None = None) -> dict[str, Any]:
    """Standardise the totals of each region and the index with the training seasons only.

    Args:
        train: Rows with ``region``, ``season``, ``total`` and ``dmi``.
        test: Rows of held-out seasons, standardised with the statistics of ``train``; ``None`` for no test rows.

    Returns:
        ``regions``, and ``region``, ``x`` and ``y`` of the training rows; with test rows also ``test_region``,
        ``test_x``, ``test_y`` and ``cutoff``, the lower tercile of the standardised training totals of each region.

    Raises:
        ValueError: If a region has fewer than three training seasons.
    """
    regions = sorted(train["region"].unique())
    seasons = train.drop_duplicates("season")["dmi"].to_numpy()
    out: dict[str, Any] = {"regions": regions}
    index = {name: number for number, name in enumerate(regions)}
    parts, cutoffs, centres = [], [], {}
    for name in regions:
        rows = train[train["region"] == name]
        if len(rows) < 3:
            raise ValueError(f"region {name} has fewer than three training seasons")
        centres[name] = (rows["total"].mean(), rows["total"].std(ddof=1))
        scaled = standardise(rows["total"].to_numpy(), rows["total"].to_numpy())
        parts.append(
            pd.DataFrame({"region": index[name], "x": standardise(rows["dmi"].to_numpy(), seasons), "y": scaled})
        )
        cutoffs.append(float(np.percentile(scaled, 100 / 3)))
    stacked = pd.concat(parts, ignore_index=True)
    season_codes = {season: number for number, season in enumerate(sorted(train["season"].unique()))}
    ordered = pd.concat([train[train["region"] == name] for name in regions], ignore_index=True)
    out.update(
        region=stacked["region"].to_numpy(),
        x=stacked["x"].to_numpy(),
        y=stacked["y"].to_numpy(),
        season=ordered["season"].map(season_codes).to_numpy(),
        seasons=sorted(train["season"].unique()),
    )
    out["cutoff"] = np.array(cutoffs)
    if test is not None:
        out["test_region"] = test["region"].map(index).to_numpy()
        out["test_x"] = standardise(test["dmi"].to_numpy(), seasons)
        mean = test["region"].map(lambda name: centres[name][0]).to_numpy(dtype=float)
        scale = test["region"].map(lambda name: centres[name][1]).to_numpy(dtype=float)
        out["test_y"] = (test["total"].to_numpy() - mean) / scale
    return out


def slope_model(
    data: dict,
    pooling: str = "partial",
    prior: tuple[float, float] = PRIORS["Physical"],
    shared_season: bool = False,
) -> pm.Model:
    """The regression of the standardised total on the standardised index, with a slope for each region.

    The regions of one season share the ocean, so their totals are not independent: after the dipole, the residuals of
    the six regions correlate at about 0.75. With ``shared_season`` every season adds one normal effect that all its
    regions share, which makes the effective sample the number of seasons and not the number of totals, and widens the
    posterior of the slope accordingly.

    Args:
        data: The output of :func:`prepare`.
        pooling: ``"partial"``, ``"complete"`` or ``"none"``.
        prior: Mean and standard deviation of the normal prior of the slope, or of its mean under partial pooling.
        shared_season: Whether to add an effect that the regions of a season share.

    Returns:
        The PyMC model with the observed totals attached.

    Raises:
        ValueError: If ``pooling`` is not one of ``POOLING``.
    """
    if pooling not in POOLING:
        raise ValueError(f"pooling must be one of {POOLING}, got {pooling!r}")
    region = np.asarray(data["region"])
    coords = {"region": data["regions"], "obs": np.arange(region.size), "season": data["seasons"]}
    with pm.Model(coords=coords) as model:
        intercept = pm.Normal("intercept", 0.0, 0.5, dims="region")
        noise = pm.HalfNormal("noise", 1.0, dims="region")
        if pooling == "partial":
            centre = pm.Normal("centre", *prior)
            spread = pm.HalfNormal("spread", 0.3)
            offset = pm.Normal("offset", 0.0, 1.0, dims="region")
            slope = pm.Deterministic("slope", centre + spread * offset, dims="region")
        elif pooling == "complete":
            common = pm.Normal("common", *prior)
            slope = pm.Deterministic("slope", common + pm.math.zeros(len(data["regions"])), dims="region")
        else:
            slope = pm.Normal("slope", *prior, dims="region")
        mean = intercept[region] + slope[region] * np.asarray(data["x"])
        if shared_season:
            season_scale = pm.HalfNormal("season_scale", 1.0)
            season_offset = pm.Normal("season_offset", 0.0, 1.0, dims="season")
            mean = mean + season_scale * season_offset[np.asarray(data["season"])]
        pm.Normal("total", mean, noise[region], observed=np.asarray(data["y"]), dims="obs")
    return model


def sample(model: pm.Model, seed: int, draws: int = 500, tune: int = 500, chains: int = 4) -> tuple:
    """Sample a model and report its divergences.

    Args:
        model: The model from :func:`slope_model`.
        seed: Seed of the sampler.
        draws: Draws per chain.
        tune: Tuning draws per chain.
        chains: Number of chains.

    Returns:
        The inference data and the number of divergent transitions.
    """
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=min(chains, 2),
            target_accept=0.95,
            random_seed=seed,
            progressbar=False,
        )
    return idata, int(dataset(idata, "sample_stats")["diverging"].sum())


def predictive(
    idata, region: np.ndarray, x: np.ndarray, generator: np.random.Generator, draws: int = 1000
) -> np.ndarray:
    """Draws of the standardised total of new seasons from the posterior predictive distribution.

    When the model has a shared season effect, one effect is drawn for each posterior sample and shared by every
    column, so the columns are taken to be the regions of one new season.

    Args:
        idata: A fit of :func:`slope_model`.
        region: Region index of each new forecast.
        x: Standardised index of each new forecast.
        generator: Source of the random draws.
        draws: Number of draws.

    Returns:
        An array of shape ``(draws, len(x))``.
    """
    posterior = dataset(idata).stack(sample=("chain", "draw"))
    pick = generator.choice(posterior.sizes["sample"], size=draws, replace=posterior.sizes["sample"] < draws)
    intercept = posterior["intercept"].transpose("sample", "region").to_numpy()[pick]
    slope = posterior["slope"].transpose("sample", "region").to_numpy()[pick]
    noise = posterior["noise"].transpose("sample", "region").to_numpy()[pick]
    region, x = np.asarray(region), np.asarray(x, dtype=float)
    mean = intercept[:, region] + slope[:, region] * x[None, :]
    shared = 0.0
    if "season_scale" in posterior:
        shared = posterior["season_scale"].to_numpy()[pick][:, None] * generator.standard_normal((draws, 1))
    return mean + shared + noise[:, region] * generator.standard_normal(mean.shape)
