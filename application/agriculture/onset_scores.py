"""Scores of an onset forecast on held-out seasons: probability by day, calibration and the loss of the planting day.

A forecast of the onset is a set of draws of the days elapsed since 1 November. It is scored as the distribution that it
is, through the probability that the onset has come by day ``t``, which is compared with what happened. A season in
which the rule did not fire in the window is known to have had no onset by any day of the window, so it is a plain
zero for those days and needs no special treatment there. The probability integral transform (PIT) does need one,
because the day of a censored onset is not known: it is drawn at random between the forecast probability of the end of
the window and one, which keeps it uniform when the forecast is calibrated.

Every function takes arrays with one row for each region-season, so the functions are pure and can be tested without a
sampler.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from twiga.core.metrics.parametric import brier_score

from application.agriculture import decision
from application.agriculture.onset import WINDOW_DAYS

DAYS = np.arange(1.0, WINDOW_DAYS + 1.0)  # candidate days: 1 November is day 1, 31 January is day 92


def probability_by_day(draws: np.ndarray, days: np.ndarray = DAYS) -> np.ndarray:
    """Probability that the onset has come by each day, from draws of the onset.

    Args:
        draws: Draws of the onset, shape ``(rows, draws)``; a draw beyond the window is an onset after it.
        days: Days at which to evaluate.

    Returns:
        An array of shape ``(rows, len(days))``.

    Raises:
        ValueError: If ``draws`` is not two-dimensional.
    """
    draws = np.asarray(draws, dtype=float)
    if draws.ndim != 2:
        raise ValueError("draws must have one row for each forecast and one column for each draw")
    return (draws[:, :, None] <= np.asarray(days, dtype=float)[None, None, :]).mean(axis=1)


def climatology_probability(outcomes: np.ndarray, days: np.ndarray = DAYS) -> np.ndarray:
    """Probability that the onset has come by each day in the record of other seasons, the baseline forecast.

    Args:
        outcomes: Onsets of the other seasons of one region, in days; ``inf`` for a season without an onset.
        days: Days at which to evaluate.

    Returns:
        The share of the outcomes that are at or before each day, shape ``(len(days),)``.

    Raises:
        ValueError: If there are no outcomes.
    """
    outcomes = np.asarray(outcomes, dtype=float).ravel()
    if outcomes.size == 0:
        raise ValueError("the climatology needs at least one season")
    return (outcomes[:, None] <= np.asarray(days, dtype=float)[None, :]).mean(axis=0)


def outcome_by_day(time: np.ndarray, event: np.ndarray, days: np.ndarray = DAYS) -> np.ndarray:
    """What happened: 1 where the onset had come by the day and 0 where it had not.

    Args:
        time: Days elapsed of each record; the end of the window for a season without an onset.
        event: Whether an onset was seen.
        days: Days at which to evaluate.

    Returns:
        An array of shape ``(rows, len(days))``; a season without an onset is zero on every day of the window.
    """
    time, event = np.asarray(time, dtype=float), np.asarray(event, dtype=bool)
    return (event[:, None] & (time[:, None] <= np.asarray(days, dtype=float)[None, :])).astype(float)


def brier_by_day(samples: np.ndarray, time: np.ndarray, event: np.ndarray, days: np.ndarray = DAYS) -> np.ndarray:
    """Brier score of the event "the onset has come by the day" on each day, computed by twiga.

    The score is twiga's ``brier_score`` (Brier, 1950) applied to the draws. A season without an onset is known to have
    had none by any day of the window, so its onset is taken as infinite here and is a plain zero for every day.

    Args:
        samples: Draws of the onset, shape ``(rows, draws)``, in days elapsed; ``inf`` for a draw without an onset. The
            climatology is scored by giving the onsets of the other seasons as the draws.
        time: Days elapsed of each record, shape ``(rows,)``.
        event: Whether an onset was seen.
        days: Days at which to evaluate.

    Returns:
        The Brier score of each day, shape ``(len(days),)``.

    Raises:
        ValueError: If ``samples`` is not two-dimensional or its rows do not match the records.
    """
    samples = np.asarray(samples, dtype=float)
    time, event = np.asarray(time, dtype=float), np.asarray(event, dtype=bool)
    if samples.ndim != 2 or samples.shape[0] != time.shape[0] or event.shape != time.shape:
        raise ValueError("samples need one row for each record, with as many records in time and event")
    true = np.where(event, time, np.inf)
    return np.array([float(brier_score(true, samples.T, float(day))) for day in np.asarray(days, dtype=float)])


def skill(score: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Skill of a score against a reference score: one minus their ratio, positive where the forecast is better.

    Args:
        score: Score of the forecast, lower is better.
        reference: Score of the baseline.

    Returns:
        ``1 - score / reference``, ``NaN`` where the reference is zero.
    """
    score, reference = np.asarray(score, dtype=float), np.asarray(reference, dtype=float)
    return np.where(reference > 0.0, 1.0 - score / np.where(reference > 0.0, reference, 1.0), np.nan)


def randomised_pit(
    draws: np.ndarray, time: np.ndarray, event: np.ndarray, generator: np.random.Generator
) -> np.ndarray:
    """Probability integral transform of each record, with the censored seasons drawn at random above the window.

    For a season with an onset the value is the share of the draws below it, made continuous by a uniform jitter. For
    a season without one the onset is known only to be after the window, so its value is drawn uniformly between the
    forecast probability of the end of the window and one. If the forecast is calibrated the values are uniform.

    Args:
        draws: Draws of the onset, shape ``(rows, draws)``.
        time: Days elapsed of each record.
        event: Whether an onset was seen.
        generator: Source of the random numbers.

    Returns:
        One value between 0 and 1 for each row.
    """
    draws, time, event = np.asarray(draws, dtype=float), np.asarray(time, dtype=float), np.asarray(event, dtype=bool)
    count = draws.shape[1]
    below = (draws < time[:, None]).sum(axis=1)
    jitter = generator.uniform(size=time.size)
    seen = (below + jitter) / (count + 1.0)
    window_end = (draws <= WINDOW_DAYS).sum(axis=1) / (count + 1.0)
    unseen = window_end + jitter * (1.0 - window_end)
    return np.where(event, seen, unseen)


def reliability(probability: np.ndarray, outcome: np.ndarray, bins: int = 5) -> pd.DataFrame:
    """Observed frequency against forecast probability in equal-width bins.

    Args:
        probability: Forecast probabilities of one event, one for each record.
        outcome: Whether the event happened, same length.
        bins: Number of equal-width bins on 0 to 1.

    Returns:
        One row for each non-empty bin with ``forecast`` (mean probability), ``observed`` (frequency) and ``count``.
    """
    probability, outcome = np.asarray(probability, dtype=float).ravel(), np.asarray(outcome, dtype=float).ravel()
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    rows = [
        {
            "forecast": float(probability[index == b].mean()),
            "observed": float(outcome[index == b].mean()),
            "count": int((index == b).sum()),
        }
        for b in range(bins)
        if (index == b).any()
    ]
    return pd.DataFrame(rows, columns=["forecast", "observed", "count"])


def interval_coverage(draws: np.ndarray, time: np.ndarray, event: np.ndarray, level: float = 0.9) -> float:
    """Share of the seasons with an onset whose onset lies inside the central interval of its forecast.

    This is a share conditional on an onset in the window. A forecast that puts probability beyond the window would
    contain less than ``level`` of such onsets even if it were exact, so it is compared with
    :func:`expected_interval_coverage` and not with the level. The coverage of all seasons, those without an onset
    included, is :func:`pit_coverage`.

    Args:
        draws: Draws of the onset, shape ``(rows, draws)``.
        time: Days elapsed of each record.
        event: Whether an onset was seen; seasons without one are left out.
        level: Probability of the central interval.

    Returns:
        The share of the records with an onset that fall inside, ``NaN`` if there are none.

    Raises:
        ValueError: If the level is not between 0 and 1.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("the level must be between 0 and 1")
    draws, time, event = np.asarray(draws, dtype=float), np.asarray(time, dtype=float), np.asarray(event, dtype=bool)
    if not event.any():
        return float("nan")
    lower, upper = np.quantile(draws, [0.5 - level / 2.0, 0.5 + level / 2.0], axis=1)
    inside = (time >= lower) & (time <= upper)
    return float(inside[event].mean())


def planting_losses(
    draws: np.ndarray,
    climatology: list[np.ndarray],
    time: np.ndarray,
    event: np.ndarray,
    false_start: float,
    late_cost: float = decision.DEFAULT_LATE_COST,
    days: np.ndarray = DAYS,
) -> pd.DataFrame:
    """Realised loss of the planting day taken from the forecast and from the climatology of the other seasons.

    Each record gets two planting days, the day of least expected loss over its forecast draws and the day of least
    expected loss over the outcomes of the other seasons of its region. Both are scored against what happened.

    Args:
        draws: Draws of the onset, shape ``(rows, draws)``.
        climatology: For each row, the onsets of the other seasons of its region, ``inf`` where none came.
        time: Days elapsed of each record.
        event: Whether an onset was seen; a season without one has an infinite onset, so every planting day is a
            false start.
        false_start: Loss of planting before the onset.
        late_cost: Loss for each day of delay after the onset.
        days: Candidate planting days.

    Returns:
        One row for each record with ``forecast_day``, ``climatology_day``, ``forecast_loss`` and ``climatology_loss``.

    Raises:
        ValueError: If the inputs differ in length.
    """
    draws, time, event = np.asarray(draws, dtype=float), np.asarray(time, dtype=float), np.asarray(event, dtype=bool)
    if not (len(draws) == len(climatology) == time.size == event.size):
        raise ValueError("draws, climatology, time and event must describe the same records")
    onset = np.where(event, time, np.inf)
    forecast_day = np.array([decision.optimal_day(row, days, false_start, late_cost)["day"] for row in draws])
    climatology_day = np.array([decision.optimal_day(row, days, false_start, late_cost)["day"] for row in climatology])
    return pd.DataFrame(
        {
            "forecast_day": forecast_day,
            "climatology_day": climatology_day,
            "forecast_loss": decision.realised_loss(forecast_day, onset, false_start, late_cost),
            "climatology_loss": decision.realised_loss(climatology_day, onset, false_start, late_cost),
        }
    )


def relative_value(
    losses: pd.DataFrame, seasons: np.ndarray, draws: int = 2000, seed: int = 0, level: float = 0.9
) -> tuple[float, float, float]:
    """Relative value of the forecast over the climatology, with an interval from resampling whole seasons.

    The value is the saving in mean loss as a share of the mean loss of the climatology. It is a share of the loss and
    not of the most that could be saved, which is smaller by :func:`unavoidable_loss` because a season without an onset
    costs a false start whatever the day. The regions of a season share the ocean, so whole seasons are resampled, not
    records.

    Args:
        losses: Output of :func:`planting_losses`, one row for each record.
        seasons: Season of each record.
        draws: Number of bootstrap resamples.
        seed: Seed of the resampling.
        level: Probability of the central interval.

    Returns:
        ``(value, lower, upper)``, the relative value and the ends of its interval.

    Raises:
        ValueError: If the seasons and the losses differ in length.
    """
    seasons = np.asarray(seasons)
    if seasons.size != len(losses):
        raise ValueError("seasons and losses must have one entry for each record")
    forecast, climatology = losses["forecast_loss"].to_numpy(float), losses["climatology_loss"].to_numpy(float)
    labels = np.unique(seasons)
    sums = np.array([[forecast[seasons == s].sum(), climatology[seasons == s].sum()] for s in labels])
    generator = np.random.default_rng(seed)
    pick = generator.integers(0, labels.size, size=(draws, labels.size))
    resampled = sums[pick].sum(axis=1)
    if not sums[:, 1].sum() > 0.0:
        return float("nan"), float("nan"), float("nan")  # the climatology never loses, so there is nothing to save
    value = 1.0 - sums[:, 0].sum() / sums[:, 1].sum()
    values = 1.0 - resampled[:, 0] / np.where(resampled[:, 1] > 0.0, resampled[:, 1], np.nan)
    lower, upper = np.nanquantile(values, [0.5 - level / 2.0, 0.5 + level / 2.0])
    return float(value), float(lower), float(upper)


def climatology_outcomes(table: pd.DataFrame, frame: pd.DataFrame) -> list[np.ndarray]:
    """For each held-out record, the onsets of the other seasons of its region: the climatology it is compared with.

    Args:
        table: Rows with ``region``, ``season``, ``time`` and ``event`` for every region-season.
        frame: The held-out records, with ``region`` and ``season``.

    Returns:
        One array for each row of ``frame``: the onsets in days of the other seasons of the same region, ``inf`` for a
        season without an onset. The held-out season is never in its own climatology.
    """
    outcomes = table.assign(onset=np.where(table["event"], table["time"], np.inf))
    by_region = dict(tuple(outcomes.groupby("region")))
    return [
        by_region[row.region].loc[by_region[row.region]["season"] != row.season, "onset"].to_numpy(float)  # ty: ignore[missing-attribute]
        for row in frame.itertuples()
    ]


def value_by_ratio(
    draws: np.ndarray,
    climatology: list[np.ndarray],
    time: np.ndarray,
    event: np.ndarray,
    seasons: np.ndarray,
    ratios: tuple[float, ...] = (10.0, 30.0, 60.0),
    resamples: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Relative value of the forecast for several loss ratios, with its interval from resampled seasons.

    Args:
        draws: Draws of the onset, shape ``(rows, draws)``.
        climatology: For each row, the onsets of the other seasons of its region.
        time: Days elapsed of each record.
        event: Whether an onset was seen.
        seasons: Season of each record, which is the unit that is resampled.
        ratios: Cost of a false start in days of delay.
        resamples: Number of bootstrap resamples.
        seed: Seed of the resampling.

    Returns:
        One row for each ratio with ``ratio``, ``forecast_loss`` and ``climatology_loss`` (mean over the records),
        ``unavoidable`` (see :func:`unavoidable_loss`), ``value`` and the ends ``lower`` and ``upper`` of its interval,
        and ``attainable_value``, the saving as a share of the most that could be saved.
    """
    rows = []
    for ratio in ratios:
        losses = planting_losses(draws, climatology, time, event, ratio)
        value, lower, upper = relative_value(losses, seasons, resamples, seed)
        forecast_loss, climatology_loss = (
            float(losses["forecast_loss"].mean()),
            float(losses["climatology_loss"].mean()),
        )
        unavoidable = unavoidable_loss(event, ratio)
        room = climatology_loss - unavoidable
        rows.append(
            {
                "ratio": ratio,
                "forecast_loss": forecast_loss,
                "climatology_loss": climatology_loss,
                "unavoidable": unavoidable,
                "value": value,
                "lower": lower,
                "upper": upper,
                "attainable_value": (climatology_loss - forecast_loss) / room if room > 0.0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def value_by_group(losses: pd.DataFrame, groups: np.ndarray) -> pd.DataFrame:
    """Mean loss of the forecast and of the climatology, and the relative value, for each group of records.

    Args:
        losses: Output of :func:`planting_losses`.
        groups: Group of each record, for example its region.

    Returns:
        One row for each group with ``group``, ``forecast_loss``, ``climatology_loss``, ``saving`` (their difference)
        and ``value`` (the saving as a share of the climatology loss), ``NaN`` where the climatology loses nothing.

    Raises:
        ValueError: If the groups and the losses differ in length.
    """
    groups = np.asarray(groups)
    if groups.size != len(losses):
        raise ValueError("groups and losses must have one entry for each record")
    means = losses.groupby(groups)[["forecast_loss", "climatology_loss"]].mean()
    means["saving"] = means["climatology_loss"] - means["forecast_loss"]
    means["value"] = np.where(
        means["climatology_loss"] > 0.0,
        means["saving"] / means["climatology_loss"].where(means["climatology_loss"] > 0.0),
        np.nan,
    )
    return means.rename_axis("group").reset_index()


def pit_ecdf_difference(pit: np.ndarray, points: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Empirical distribution function of the transform values minus the uniform distribution, on a grid.

    Args:
        pit: One value between 0 and 1 for each forecast.
        points: Number of grid points on 0 to 1.

    Returns:
        The grid and the difference at each grid point, which is zero at both ends.

    Raises:
        ValueError: If there are no values.
    """
    pit = np.asarray(pit, dtype=float)
    if pit.size == 0:
        raise ValueError("the transform needs at least one value")
    grid = np.linspace(0.0, 1.0, points)
    return grid, np.searchsorted(np.sort(pit), grid, side="right") / pit.size - grid


def uniform_band(
    count: int, points: int = 101, level: float = 0.95, simulations: int = 4000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simultaneous band that the difference of :func:`pit_ecdf_difference` stays inside for uniform values.

    The band is found by simulation. Many samples of ``count`` uniform values are drawn, and the pointwise tail
    probability is lowered until the share of samples that stay inside the band at every grid point is the level. A
    pointwise interval at the same level would be too narrow, because over a whole curve some point leaves it in most
    samples. The method is that of Säilynoja, Bürkner and Vehtari (2022), in a simple form. The values of the
    simulated samples are independent, so the band is too narrow for values that are positively dependent, such as the
    regions of one season.

    Args:
        count: Number of transform values of the sample that is tested.
        points: Number of grid points on 0 to 1.
        level: Probability that a uniform sample stays inside the band over the whole grid.
        simulations: Number of simulated uniform samples.
        seed: Seed of the simulation.

    Returns:
        The grid and the lower and upper end of the band at each point.

    Raises:
        ValueError: If the count is not positive or the level is not between 0 and 1.
    """
    if count < 1:
        raise ValueError("the count must be positive")
    if not 0.0 < level < 1.0:
        raise ValueError("the level must be between 0 and 1")
    generator = np.random.default_rng(seed)
    grid = np.linspace(0.0, 1.0, points)
    sample = np.sort(generator.uniform(size=(simulations, count)), axis=1)
    difference = np.stack([np.searchsorted(row, grid, side="right") for row in sample]) / count - grid
    low, high = 0.0, (1.0 - level) / 2.0  # the pointwise tail probability that is searched
    for _ in range(30):
        tail = 0.5 * (low + high)
        lower, upper = np.quantile(difference, [tail, 1.0 - tail], axis=0)
        inside = np.mean(((difference >= lower) & (difference <= upper)).all(axis=1))
        if inside >= level:
            low = tail
        else:
            high = tail
    lower, upper = np.quantile(difference, [low, 1.0 - low], axis=0)
    return grid, lower, upper


def expected_interval_coverage(draws: np.ndarray, event: np.ndarray, level: float = 0.9) -> float:
    """Coverage among the seasons with an onset that an exact forecast would have, given its own draws.

    For a record, the central interval of its forecast contains the share ``level`` of all of the probability, but
    the observed onsets are those inside the window. The expected share is therefore the probability inside the
    interval and the window divided by the probability inside the window, averaged over the records with an onset.

    Args:
        draws: Draws of the onset, shape ``(rows, draws)``.
        event: Whether an onset was seen; the average is over these records.
        level: Probability of the central interval.

    Returns:
        The expected coverage, ``NaN`` if there is no record with an onset.

    Raises:
        ValueError: If the level is not between 0 and 1.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("the level must be between 0 and 1")
    draws, event = np.asarray(draws, dtype=float), np.asarray(event, dtype=bool)
    if not event.any():
        return float("nan")
    lower, upper = np.quantile(draws, [0.5 - level / 2.0, 0.5 + level / 2.0], axis=1)
    inside_window = draws <= WINDOW_DAYS
    inside = (draws >= lower[:, None]) & (draws <= upper[:, None]) & inside_window
    share = inside.mean(axis=1) / np.maximum(inside_window.mean(axis=1), 1e-12)
    return float(share[event].mean())


def pit_coverage(pit: np.ndarray, level: float = 0.9) -> float:
    """Share of all records, those without an onset included, whose central interval held the outcome.

    The central interval of a forecast holds the outcome exactly when the transform value lies between
    ``(1 - level) / 2`` and ``(1 + level) / 2``. The randomised value of a censored season keeps that true on average.

    Args:
        pit: One transform value for each record.
        level: Probability of the central interval.

    Returns:
        The share of records whose transform value is inside, which is ``level`` for a calibrated forecast.

    Raises:
        ValueError: If there are no values or the level is not between 0 and 1.
    """
    pit = np.asarray(pit, dtype=float)
    if pit.size == 0:
        raise ValueError("the coverage needs at least one value")
    if not 0.0 < level < 1.0:
        raise ValueError("the level must be between 0 and 1")
    return float(np.mean((pit >= 0.5 - level / 2.0) & (pit <= 0.5 + level / 2.0)))


def unavoidable_loss(event: np.ndarray, false_start: float) -> float:
    """Mean loss that no planting day inside the window can avoid, even for a farmer who knew the onset.

    In a season without an onset in the window every planting day is a false start, so a loss of ``false_start`` is
    paid whatever is done. A farmer who knew the onset would lose nothing in a season with one, so the most that any
    forecast can save is the climatology loss less this amount.

    Args:
        event: Whether an onset was seen in each record.
        false_start: Loss of planting before the onset.

    Returns:
        ``false_start`` times the share of records without an onset.

    Raises:
        ValueError: If there are no records or the loss is negative.
    """
    event = np.asarray(event, dtype=bool)
    if event.size == 0:
        raise ValueError("there must be at least one record")
    if false_start < 0.0:
        raise ValueError("the loss cannot be negative")
    return float(false_start * (~event).mean())
