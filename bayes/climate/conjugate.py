"""Closed-form update of the slope of a line through the origin when the noise is known.

With a normal prior on the slope and normal errors of known standard deviation, the posterior of the slope is normal.
Its precision, the inverse of its variance, is the precision of the prior plus the precision that the data supply, and
its mean is the average of the prior mean and the least squares slope weighted by those two precisions. The update
shows by hand what a prior does and where it stops mattering, and it is the check that a sampler has to agree with.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import NamedTuple

import numpy as np


class SlopeUpdate(NamedTuple):
    """The result of :func:`slope_update`.

    Attributes:
        least_squares: Slope of the least squares line through the origin.
        noise: Standard deviation of the residuals of that line, taken as the known noise.
        mean: Posterior mean of the slope.
        sd: Posterior standard deviation of the slope.
        lower: Lower end of the central interval of the posterior.
        upper: Upper end of the central interval of the posterior.
        prior_share: Part of the posterior precision that comes from the prior.
        points: Number of points.
    """

    least_squares: float
    noise: float
    mean: float
    sd: float
    lower: float
    upper: float
    prior_share: float
    points: int


def slope_update(x: np.ndarray, y: np.ndarray, centre: float, spread: float, level: float = 0.9) -> SlopeUpdate:
    """Posterior of the slope of ``y = b x + error`` for a normal prior on ``b`` and a known noise.

    The noise is the standard deviation of the residuals about the least squares line, a plug-in value that leaves out
    the uncertainty about the noise itself, so the interval is slightly narrower than the one of a sampler that treats
    the noise as unknown.

    Args:
        x: Values of the predictor.
        y: Values of the response, of the same length.
        centre: Mean of the normal prior of the slope.
        spread: Standard deviation of that prior.
        level: Probability of the central interval.

    Returns:
        The least squares slope, the noise, the posterior mean and standard deviation, the interval, the share of the
        precision that comes from the prior and the number of points.

    Raises:
        ValueError: If the lengths differ, if there are fewer than three points, if the predictor is zero everywhere,
            if the spread is not positive or if the level is not between 0 and 1.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be one-dimensional and of the same length")
    if x.size < 3:
        raise ValueError("at least three points are needed")
    if not float(x @ x) > 0.0:
        raise ValueError("the predictor must not be zero everywhere")
    if not spread > 0.0:
        raise ValueError("the spread of the prior must be positive")
    if not 0.0 < level < 1.0:
        raise ValueError("the level must be between 0 and 1")
    least_squares = float(x @ y / (x @ x))
    noise = float(np.sqrt(np.mean((y - least_squares * x) ** 2)))
    precision = 1.0 / spread**2 + float(x @ x) / noise**2
    mean = (centre / spread**2 + float(x @ y) / noise**2) / precision
    sd = precision**-0.5
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    return SlopeUpdate(
        least_squares, noise, mean, sd, mean - z * sd, mean + z * sd, 1.0 / spread**2 / precision, int(x.size)
    )
