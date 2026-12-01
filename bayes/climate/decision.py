"""The planting decision: plant on a day or wait, when planting before the onset costs much more than planting after it.

A farmer who plants on day ``d`` and finds that the onset ``T`` comes later (``T > d``) loses the seed, the labour and
the time, a false start that costs ``false_start``. A farmer who plants on or after the onset loses ``late_cost`` for
each day of delay, ``late_cost * (d - T)``. The expected loss of a day is the mean of this loss over draws of the onset
from the predictive distribution, and the recommended day is the day of least expected loss.

For a continuous onset with distribution function ``F`` and density ``f``, the expected loss is
``false_start * (1 - F(d)) + late_cost * E[(d - T)+]``, whose derivative in ``d`` is
``late_cost * F(d) - false_start * f(d)``. The optimum is therefore where ``F(d) / f(d) = false_start / late_cost``,
which is not a quantile of the distribution: it depends on the density at the day as well as on the probability that
the onset has come, and for an exponential onset with rate ``rate`` it is ``ln(1 + rate * ratio) / rate``.

A draw later than every candidate day is a false start for every day. If all the draws are such, the curve is flat,
the first day is returned and the plateau spans every candidate: the date is then uninformative, which is the answer
"wait for the rain" that a calendar date cannot give, and the plateau is what shows it.
"""

from __future__ import annotations

import numpy as np

DEFAULT_FALSE_START = 30.0  # a false start costs as much as thirty days of delay
DEFAULT_LATE_COST = 1.0
PLATEAU = 0.05  # days within this share of the least loss are practically as good


def expected_loss(
    onset: np.ndarray, days: np.ndarray, false_start: float = DEFAULT_FALSE_START, late_cost: float = DEFAULT_LATE_COST
) -> np.ndarray:
    """The expected loss of planting on each candidate day, over draws of the onset.

    Args:
        onset: Draws of the onset in days, shape ``(draws,)``, not censored.
        days: Candidate planting days.
        false_start: Loss of planting before the onset, not negative.
        late_cost: Loss for each day of planting after the onset, not negative.

    Returns:
        The mean loss of each candidate day, shape ``(len(days),)``.

    Raises:
        ValueError: If there are no draws or a cost is negative.
    """
    onset = np.asarray(onset, dtype=float).ravel()
    days = np.asarray(days, dtype=float)
    if onset.size == 0:
        raise ValueError("the onset needs at least one draw")
    if false_start < 0 or late_cost < 0:
        raise ValueError("the costs cannot be negative")
    early = onset[None, :] > days[:, None]  # planted before the onset: a false start
    loss = np.where(early, false_start, late_cost * (days[:, None] - onset[None, :]))
    return loss.mean(axis=1)


def optimal_day(
    onset: np.ndarray,
    days: np.ndarray,
    false_start: float = DEFAULT_FALSE_START,
    late_cost: float = DEFAULT_LATE_COST,
) -> dict[str, float | np.ndarray]:
    """The day of least expected loss, with the loss curve behind it and the days that are nearly as good.

    Args:
        onset: Draws of the onset in days, not censored.
        days: Candidate planting days, increasing.
        false_start: Loss of planting before the onset.
        late_cost: Loss for each day of planting after the onset.

    Returns:
        ``day`` and ``loss`` of the best candidate (the first of equal ones), ``plateau_from`` and ``plateau_to``, the
        first and last candidate whose loss is within ``PLATEAU`` of the least, ``median``, the median of the draws, and
        the ``curve`` over ``days``.

    Raises:
        ValueError: If the days are not increasing.
    """
    days = np.asarray(days, dtype=float)
    if np.any(np.diff(days) <= 0):
        raise ValueError("the candidate days must be increasing")
    curve = expected_loss(onset, days, false_start, late_cost)
    best = int(np.argmin(curve))
    near = days[curve <= curve[best] * (1.0 + PLATEAU)]
    return {
        "day": float(days[best]),
        "loss": float(curve[best]),
        "plateau_from": float(near.min()),
        "plateau_to": float(near.max()),
        "median": float(np.median(onset)),
        "curve": curve,
    }


def realised_loss(
    planted: np.ndarray,
    onset: np.ndarray,
    false_start: float = DEFAULT_FALSE_START,
    late_cost: float = DEFAULT_LATE_COST,
) -> np.ndarray:
    """The loss that actually occurred when planting on given days in seasons with given onsets.

    Args:
        planted: Planting day of each season.
        onset: Observed onset of each season, in days; ``inf`` for a season in which it did not come in the window.
        false_start: Loss of planting before the onset.
        late_cost: Loss for each day of planting after the onset.

    Returns:
        The loss of each season.

    Raises:
        ValueError: If the two arrays differ in length.
    """
    planted, onset = np.asarray(planted, dtype=float), np.asarray(onset, dtype=float)
    if planted.shape != onset.shape:
        raise ValueError("planted and onset must have the same shape")
    delay = planted - np.where(np.isfinite(onset), onset, 0.0)
    return np.where(planted < onset, false_start, late_cost * delay)


def by_ratio(
    onset: np.ndarray, days: np.ndarray, ratios: tuple[float, ...]
) -> dict[float, dict[str, float | np.ndarray]]:
    """The day of least expected loss for each ratio of the cost of a false start to the cost of a day of delay.

    Args:
        onset: Onsets of the record in days, ``inf`` where none came.
        days: Candidate planting days, increasing.
        ratios: Costs of a false start in units of the cost of a day of delay.

    Returns:
        For each ratio, the output of :func:`optimal_day` with that cost of a false start.
    """
    return {float(ratio): optimal_day(onset, days, false_start=float(ratio)) for ratio in ratios}
