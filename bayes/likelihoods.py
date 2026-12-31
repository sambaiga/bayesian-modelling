"""Likelihoods for counts and for censored durations, with the conventions of the package in one place.

PyMC already provides the distributions. What differs between models is the convention for using them, and a mistake in
a convention does not raise an error: it fits the wrong model. This module fixes three conventions and tests each
against ``scipy``.

* A count with an exposure (the days a shop was open, the hours a meter reported) has a mean that is the rate times the
  exposure, and a dispersion that does not scale with it: :func:`negative_binomial`.
* Counts with more zeros than a negative binomial gives, such as a product that is not stocked on some days, add a
  probability of a structural zero: :func:`zero_inflated_negative_binomial`.
* A duration that has not ended by the time of the record enters through its survival function and not through its
  density, which is right censoring: :func:`right_censored`. Treating the
  censored time as an observed end biases the mean downwards, which is the error that the convention prevents.
"""

from __future__ import annotations

import numpy as np
import pymc as pm
from pytensor.tensor.variable import TensorVariable

Parameter = float | TensorVariable


def censor_bounds(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Upper bound of each record for ``pm.Censored``: infinity when the end was observed, the time when it was not.

    A record whose value equals its upper bound is censored there, so it contributes the probability of lasting longer
    than the time, and a record with an infinite bound contributes its density.

    Args:
        time: Time of the end, or the last time observed when the end was not.
        event: Whether the end was observed, ``True`` or one, or censored, ``False`` or zero.

    Returns:
        The upper bounds, in the shape of ``time``.

    Raises:
        ValueError: If the shapes differ or a time is not positive.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    if time.shape != event.shape:
        raise ValueError("the times and the events must have the same shape")
    if np.any(time <= 0):
        raise ValueError("a time must be positive")
    return np.where(event, np.inf, time)


def right_censored(
    name: str, dist: pm.Distribution, time: np.ndarray, event: np.ndarray, dims: str | None = None
) -> TensorVariable:
    """Observed duration of a distribution, with the records that have not ended entering as right censored.

    Call it inside a model context, with ``dist`` made by ``Distribution.dist`` so that it has no name yet.

    Args:
        name: Name of the observed variable.
        dist: The distribution of the duration, for example ``pm.Weibull.dist(alpha=2.0, beta=1.0)``.
        time: Time of the end, or the last time observed when the end was not.
        event: Whether the end was observed.
        dims: Dimension of the records in the model.

    Returns:
        The observed variable.
    """
    upper = censor_bounds(time, event)
    return pm.Censored(name, dist, lower=None, upper=upper, observed=np.asarray(time, dtype=float), dims=dims)


def negative_binomial(
    name: str,
    rate: Parameter,
    dispersion: Parameter,
    exposure: np.ndarray | float = 1.0,
    observed: np.ndarray | None = None,
    dims: str | tuple[str, ...] | None = None,
) -> pm.NegativeBinomial:
    """Negative binomial count whose mean is the rate times the exposure.

    The variance is ``mean + mean^2 / dispersion``, so a large dispersion approaches the Poisson. The dispersion is
    shared by the records, as it describes the extra variation of the process and not the length of the period.

    Args:
        name: Name of the variable.
        rate: Mean count per unit of exposure, positive.
        dispersion: Dispersion ``alpha`` of the negative binomial, positive.
        exposure: Exposure of each record, positive; one for records of equal length.
        observed: The counts, or ``None`` to define the variable without data.
        dims: Dimension, or dimensions, of the records in the model.

    Returns:
        The variable.

    Raises:
        ValueError: If an exposure is not positive.
    """
    exposure = np.asarray(exposure, dtype=float)
    if np.any(exposure <= 0):
        raise ValueError("an exposure must be positive")
    return pm.NegativeBinomial(name, mu=rate * exposure, alpha=dispersion, observed=observed, dims=dims)


def zero_inflated_negative_binomial(
    name: str,
    zero_probability: Parameter,
    rate: Parameter,
    dispersion: Parameter,
    exposure: np.ndarray | float = 1.0,
    observed: np.ndarray | None = None,
    dims: str | None = None,
) -> pm.ZeroInflatedNegativeBinomial:
    """Negative binomial count with an extra probability of a structural zero.

    With probability ``zero_probability`` the count is zero because the process is off, and otherwise it is a
    negative binomial of :func:`negative_binomial`. A zero can therefore come from either, which is why the zeros of a
    product that is sometimes unavailable need this form and not a larger dispersion.

    Args:
        name: Name of the variable.
        zero_probability: Probability of a structural zero, between zero and one.
        rate: Mean count per unit of exposure when the process is on, positive.
        dispersion: Dispersion of the negative binomial, positive.
        exposure: Exposure of each record, positive.
        observed: The counts, or ``None``.
        dims: Dimension of the records in the model.

    Returns:
        The variable.

    Raises:
        ValueError: If an exposure is not positive.
    """
    exposure = np.asarray(exposure, dtype=float)
    if np.any(exposure <= 0):
        raise ValueError("an exposure must be positive")
    return pm.ZeroInflatedNegativeBinomial(
        name, psi=1.0 - zero_probability, mu=rate * exposure, alpha=dispersion, observed=observed, dims=dims
    )
