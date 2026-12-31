"""Partial pooling of group means, with no pooling and complete pooling as the two ends of one switch.

A set of groups, such as cells, regions or series, each has few observations. Estimating every group alone
(no pooling) is noisy, and treating all groups as one (complete pooling) hides real differences. Partial pooling gives
every group a mean ``theta_j`` drawn from a common distribution with centre ``mu`` and spread ``tau``. For observations
with known noise ``sigma`` the posterior mean of a group is a weighted average of the group mean and the centre,

    theta_j = (1 - B_j) * ybar_j + B_j * mu,    B_j = sigma^2 / (sigma^2 + n_j * tau^2),

so a group with few observations is pulled further towards the centre (Efron and Morris, 1975).
:func:`shrinkage_weight` is this closed form, and the tests check the sampler against it.

The model is non-centred, ``theta_j = mu + tau * z_j`` with ``z_j`` standard normal, which samples well when a group
has little data (Betancourt and Girolami, 2015). Both records were checked on Crossref on 30 December 2026; the
works themselves were not opened, and the tests check the formula instead of relying on the citation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pymc as pm

POOLING = ("none", "complete", "partial")
"""The three ways of treating the groups."""


def shrinkage_weight(count: np.ndarray | float, sigma: float, tau: float) -> np.ndarray | float:
    """Weight that the posterior mean of a group puts on the common centre, ``sigma^2 / (sigma^2 + count * tau^2)``.

    The weight is one for a group without observations, which then has the centre as its mean, and it falls towards
    zero as the group has more observations or the groups differ more.

    Args:
        count: Number of observations of the group, or an array of them.
        sigma: Standard deviation of one observation around its group mean, which must be positive.
        tau: Standard deviation of the group means around the centre, which must be positive.

    Returns:
        The weight, of the shape of ``count``.

    Raises:
        ValueError: If ``sigma`` or ``tau`` is not positive, or a count is negative.

    Examples:
        >>> float(shrinkage_weight(4, sigma=2.0, tau=1.0))
        0.5
    """
    if sigma <= 0 or tau <= 0:
        raise ValueError("sigma and tau must be positive")
    count = np.asarray(count, dtype=float)
    if np.any(count < 0):
        raise ValueError("a count cannot be negative")
    weight = sigma**2 / (sigma**2 + count * tau**2)
    return float(weight) if weight.ndim == 0 else weight


def pooled_effect(
    name: str,
    dims: str,
    size: int,
    pooling: str,
    prior: tuple[float, float],
    spread_scale: float,
    centre_name: str = "centre",
    spread_name: str = "spread",
    offset_name: str = "offset",
    common_name: str = "common",
) -> Any:
    """One effect for each group, tied together at the level of pooling that is named, inside a model context.

    Partial pooling draws the effect from a normal law with centre ``centre`` and spread ``spread`` through standard
    normal offsets (the non-centred form). Complete pooling gives every group the one value ``common``. No pooling
    gives each group an independent normal effect with the prior itself. The variable names are arguments, so that a
    model keeps the names that its stored fits and tables already use.

    Args:
        name: Name of the effect, a deterministic variable for partial and complete pooling.
        dims: Name of the model coordinate that indexes the groups.
        size: Number of groups.
        pooling: ``"none"``, ``"complete"`` or ``"partial"``.
        prior: Mean and standard deviation of the normal prior of the effect, or of its centre under partial pooling.
        spread_scale: Scale of the half-normal prior of the spread under partial pooling.
        centre_name: Name of the centre under partial pooling.
        spread_name: Name of the spread under partial pooling.
        offset_name: Name of the standardised offsets under partial pooling.
        common_name: Name of the shared value under complete pooling.

    Returns:
        The variable of the effect, one value for each group.

    Raises:
        ValueError: If the pooling is unknown.
    """
    if pooling not in POOLING:
        raise ValueError(f"the pooling must be one of {POOLING}, not {pooling!r}")
    if pooling == "partial":
        centre = pm.Normal(centre_name, *prior)
        spread = pm.HalfNormal(spread_name, spread_scale)
        offset = pm.Normal(offset_name, 0.0, 1.0, dims=dims)
        return pm.Deterministic(name, centre + spread * offset, dims=dims)
    if pooling == "complete":
        common = pm.Normal(common_name, *prior)
        return pm.Deterministic(name, common + pm.math.zeros(size), dims=dims)
    return pm.Normal(name, *prior, dims=dims)


def group_means_model(
    values: np.ndarray,
    groups: np.ndarray,
    pooling: str = "partial",
    centre: float | None = None,
    spread: float | None = None,
    noise: float | None = None,
) -> pm.Model:
    """Model of the means of groups of normal observations, with the pooling chosen by name.

    Each of ``centre``, ``spread`` and ``noise`` is held fixed when a number is given and estimated when ``None``.
    Fixing all three gives the closed form of :func:`shrinkage_weight`. The estimated ones have weakly informative
    priors on the scale of the data: the centre is normal around the sample mean with twice the sample standard
    deviation, and the spread and noise are half-normal with the sample standard deviation.

    Args:
        values: Observations.
        groups: Group of each observation, as labels of any type.
        pooling: ``"none"`` (each group alone), ``"complete"`` (one mean for all) or ``"partial"``.
        centre: Common centre ``mu`` of the group means, or ``None`` to estimate it.
        spread: Spread ``tau`` of the group means around the centre, or ``None`` to estimate it. It is not used when
            the pooling is ``"none"`` or ``"complete"``.
        noise: Standard deviation ``sigma`` of an observation around its group mean, or ``None`` to estimate it.

    Returns:
        The PyMC model, with the coordinate ``group`` and the variable ``theta`` of the group means.

    Raises:
        ValueError: If the pooling is unknown, the arrays differ in length or a fixed value is not positive.
    """
    if pooling not in POOLING:
        raise ValueError(f"the pooling must be one of {POOLING}, not {pooling!r}")
    values = np.asarray(values, dtype=float)
    index, labels = pd.factorize(np.asarray(groups))
    if len(values) != len(index):
        raise ValueError("the values and the groups must have the same length")
    if (spread is not None and spread <= 0) or (noise is not None and noise <= 0):
        raise ValueError("a fixed spread or noise must be positive")
    scale = float(values.std()) or 1.0
    with pm.Model(coords={"group": labels}) as model:
        mu = pm.Normal("mu", float(values.mean()), 2.0 * scale) if centre is None else pm.Data("mu", float(centre))
        sigma = pm.HalfNormal("sigma", scale) if noise is None else pm.Data("sigma", float(noise))
        if pooling == "complete":
            theta = pm.Deterministic("theta", mu + pm.math.zeros(len(labels)), dims="group")
        elif pooling == "none":
            theta = pm.Normal("theta", float(values.mean()), 2.0 * scale, dims="group")
        else:
            tau = pm.HalfNormal("tau", scale) if spread is None else pm.Data("tau", float(spread))
            offset = pm.Normal("offset", 0.0, 1.0, dims="group")
            theta = pm.Deterministic("theta", mu + tau * offset, dims="group")
        pm.Normal("y", theta[index], sigma, observed=values)
    return model


def new_group_draws(idata, generator: np.random.Generator) -> np.ndarray:
    """Draws of the mean of a group that was not in the data, from the posterior of the centre and the spread.

    A new group has no observations of its own, so its mean is ``mu + tau * z`` with the posterior draws of ``mu`` and
    ``tau`` and a new standard normal ``z``. This is the prediction that complete pooling cannot make wide enough and
    that no pooling cannot make at all.

    Args:
        idata: Inference data of a model fitted by :func:`group_means_model` with partial pooling and an estimated
            centre and spread.
        generator: Source of the random draws.

    Returns:
        One draw of the new group mean for every posterior draw.
    """
    posterior = idata.posterior
    mu = posterior["mu"].to_numpy().ravel()
    tau = posterior["tau"].to_numpy().ravel()
    return mu + tau * generator.standard_normal(mu.shape)
