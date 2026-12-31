"""A constant failure rate learned from a pilot: the Gamma prior, the Poisson likelihood and the decision they inform.

A pilot runs identical machines for a fixed time and records the failures. With a constant rate of failure ``theta``
per machine-year, the number of failures in ``exposure`` machine-years is Poisson with mean ``theta * exposure``, and
a Gamma prior on ``theta`` is conjugate: the posterior is Gamma again, which gives an exact answer to check the sampler
against. The lifetime of a machine is exponential with mean ``1 / theta``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm
from scipy import stats

DAYS_PER_YEAR = 365.25


def exposure_years(machines: int, days: int, failure_days: list[int]) -> float:
    """Machine-years of operation of a pilot in which the failed machines stop at their day of failure.

    Args:
        machines: Number of machines at the start of the pilot.
        days: Length of the pilot in days.
        failure_days: Day of each failure, within the pilot.

    Returns:
        The total time that the machines ran, in years.

    Raises:
        ValueError: If a failure falls outside the pilot or there are more failures than machines.
    """
    if len(failure_days) > machines:
        raise ValueError("there are more failures than machines")
    if any(day < 0 or day > days for day in failure_days):
        raise ValueError("a failure falls outside the pilot")
    running = machines - len(failure_days)
    return (running * days + sum(failure_days)) / DAYS_PER_YEAR


def gamma_posterior(shape: float, rate: float, failures: int, exposure: float) -> tuple[float, float]:
    """Shape and rate of the Gamma posterior of the failure rate, from the conjugate update.

    Args:
        shape: Shape of the Gamma prior.
        rate: Rate of the Gamma prior, in machine-years.
        failures: Number of failures in the pilot.
        exposure: Machine-years of the pilot.

    Returns:
        The shape and rate of the posterior.

    Raises:
        ValueError: If a parameter is not positive, or the failures or the exposure are negative.
    """
    if shape <= 0 or rate <= 0:
        raise ValueError("the prior shape and rate must be positive")
    if failures < 0 or exposure < 0:
        raise ValueError("failures and exposure cannot be negative")
    return shape + failures, rate + exposure


def data_weight(rate: float, exposure: float) -> float:
    """Share of the way that the pilot moves the mean of a Gamma prior of the failure rate towards its own estimate.

    The posterior mean is a weighted average of the prior mean and the estimate of the pilot alone, ``failures /
    exposure``. The prior weighs ``rate`` machine-years and the pilot ``exposure`` machine-years, so the pilot's share
    is ``exposure / (rate + exposure)``: 0 means that the prior ignores the data and 1 that only the data count.

    Args:
        rate: Rate of the Gamma prior, which is the weight of the prior in machine-years.
        exposure: Machine-years of the pilot.

    Returns:
        The weight of the pilot, between 0 and 1.

    Raises:
        ValueError: If the rate is not positive or the exposure is negative.
    """
    if rate <= 0 or exposure < 0:
        raise ValueError("the prior rate must be positive and the exposure cannot be negative")
    return exposure / (rate + exposure)


def pilot_to_date(machines: int, day: int, failure_days: list[int]) -> tuple[int, float]:
    """Failures and machine-years of a pilot that has run for ``day`` days, with the machines that failed stopped.

    Args:
        machines: Number of machines at the start of the pilot.
        day: Days run so far.
        failure_days: Day of each failure over the whole pilot.

    Returns:
        The failures observed up to ``day`` and the exposure up to ``day`` in machine-years.

    Raises:
        ValueError: If ``day`` is negative.
    """
    if day < 0:
        raise ValueError("day cannot be negative")
    seen = [d for d in failure_days if d <= day]
    return len(seen), exposure_years(machines, day, seen)


def settling(
    shape: float,
    rate: float,
    extra: np.ndarray,
    break_even: float,
    generator: np.random.Generator,
    draws: int = 20000,
    level: float = 0.9,
) -> pd.DataFrame:
    """What more pilot would do to the decision: the probability that the contract pays after ``extra`` machine-years.

    The failures of the extra pilot are drawn from the posterior predictive of the current Gamma posterior, the
    posterior is updated with them in closed form, and the probability that the contract pays off, which is the
    probability that the failure rate exceeds ``break_even``, is read from the updated posterior. The spread over the
    draws is the spread over the pilots that might happen.

    Args:
        shape: Shape of the current posterior.
        rate: Rate of the current posterior, in machine-years.
        extra: Machine-years of the extra pilot to consider, from zero.
        break_even: Failure rate above which the contract pays off.
        generator: Source of the draws.
        draws: Number of simulated extra pilots for each amount.
        level: Central probability of the band of the updated probability.

    Returns:
        One row for each amount with ``extra``, ``mean``, ``median``, ``lower`` and ``upper`` of the probability
        that the contract pays off, and ``settled``, the share of simulated pilots after which it is at most 0.1 or
        at least 0.9.

    Raises:
        ValueError: If an amount is negative or the level is outside (0, 1).
    """
    amounts = np.asarray(extra, dtype=float)
    if np.any(amounts < 0) or not 0.0 < level < 1.0:
        raise ValueError("the extra exposure cannot be negative and the level must lie between 0 and 1")
    theta = generator.gamma(shape, 1.0 / rate, draws)
    order = np.argsort(amounts)
    sorted_amounts = amounts[order]
    steps = np.diff(
        sorted_amounts, prepend=0.0
    )  # the extra pilot is one process, so a longer pilot extends a shorter one
    counts = np.cumsum(generator.poisson(np.outer(theta, steps)), axis=1)
    rows = []
    for column, amount in enumerate(sorted_amounts):
        pays = stats.gamma.sf(break_even, shape + counts[:, column], scale=1.0 / (rate + amount))
        low, mid, high = np.quantile(pays, [(1 - level) / 2, 0.5, (1 + level) / 2])
        rows.append(
            {
                "extra": float(amount),
                "mean": float(pays.mean()),
                "median": float(mid),
                "lower": float(low),
                "upper": float(high),
                "settled": float(np.mean((pays <= 0.1) | (pays >= 0.9))),
            }
        )
    return pd.DataFrame(rows)


def updating_path(
    shape: float, rate: float, machines: int, failure_days: list[int], days: int, level: float = 0.9
) -> pd.DataFrame:
    """Posterior mean and central interval of the failure rate at the end of each day of the pilot.

    Args:
        shape: Shape of the Gamma prior.
        rate: Rate of the Gamma prior, in machine-years.
        machines: Number of machines at the start of the pilot.
        failure_days: Day of each failure.
        days: Length of the pilot in days; the path runs from day 0 (the prior) to this day.
        level: Probability of the interval.

    Returns:
        One row for each day with ``day``, ``mean``, ``lower`` and ``upper`` of the failure rate per machine-year.

    Raises:
        ValueError: If the level is outside (0, 1).
    """
    if not 0.0 < level < 1.0:
        raise ValueError("the level must lie between 0 and 1")
    rows = []
    for day in range(days + 1):
        failures, exposure = pilot_to_date(machines, day, failure_days)
        post_shape, post_rate = gamma_posterior(shape, rate, failures, exposure)
        low, high = stats.gamma.ppf([(1 - level) / 2, (1 + level) / 2], post_shape, scale=1.0 / post_rate)
        rows.append({"day": day, "mean": post_shape / post_rate, "lower": float(low), "upper": float(high)})
    return pd.DataFrame(rows)


def failure_model(shape: float, rate: float, failures: int, exposure: float) -> pm.Model:
    """The Gamma-Poisson model of the pilot, for the sampler.

    Args:
        shape: Shape of the Gamma prior.
        rate: Rate of the Gamma prior, in machine-years.
        failures: Number of failures in the pilot.
        exposure: Machine-years of the pilot.

    Returns:
        The PyMC model, with the rate ``theta`` and the observed failures.
    """
    with pm.Model() as model:
        theta = pm.Gamma("theta", alpha=shape, beta=rate)
        pm.Poisson("failures", mu=theta * exposure, observed=failures)
    return model


def failure_probability(theta: np.ndarray, years: float) -> float:
    """Probability that a machine fails within ``years``, averaged over the draws of the rate.

    Args:
        theta: Draws of the failure rate per machine-year.
        years: Time of interest in years.

    Returns:
        The posterior predictive probability ``mean(1 - exp(-theta * years))``.
    """
    return float(np.mean(-np.expm1(-np.asarray(theta) * years)))


def survival(theta: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Probability that a machine survives each time in ``years``, averaged over the draws of the rate.

    Args:
        theta: Draws of the failure rate per machine-year.
        years: Times in years.

    Returns:
        The posterior predictive survival curve, one value for each time.
    """
    return np.exp(-np.outer(np.asarray(years, dtype=float), np.asarray(theta))).mean(axis=1)


def survival_band(theta: np.ndarray, years: np.ndarray, level: float = 0.9) -> pd.DataFrame:
    """Central interval of the survival probability at each time, over the posterior draws of the rate.

    :func:`survival` averages over the draws; this keeps their spread, which is what is left to learn about a machine
    after the pilot.

    Args:
        theta: Draws of the failure rate per machine-year.
        years: Times in years.
        level: Probability of the interval.

    Returns:
        One row for each time with ``years``, ``low`` and ``high``.

    Raises:
        ValueError: If the level is outside (0, 1).
    """
    if not 0.0 < level < 1.0:
        raise ValueError("the level must lie between 0 and 1")
    grid = np.asarray(years, dtype=float)
    curves = np.exp(-np.outer(grid, np.asarray(theta, dtype=float)))
    low, high = np.quantile(curves, [(1 - level) / 2, (1 + level) / 2], axis=1)
    return pd.DataFrame({"years": grid, "low": low, "high": high})


def lifetime_interval(theta: np.ndarray, level: float = 0.9) -> tuple[float, float, float]:
    """Median and central interval of the mean lifetime ``1 / theta``, in years.

    Args:
        theta: Draws of the failure rate per machine-year.
        level: Probability of the interval.

    Returns:
        The lower end, the median and the upper end.
    """
    lifetime = 1.0 / np.asarray(theta)
    lower, median, upper = np.quantile(lifetime, [(1 - level) / 2, 0.5, (1 + level) / 2])
    return float(lower), float(median), float(upper)


def contract_worth(theta: np.ndarray, years: float, repair: float, price: float) -> tuple[float, float]:
    """Expected cost of repairs over the contract period and the probability that they exceed the price.

    Failures of a repaired machine are taken to follow the same constant rate, so the expected number of repairs in
    ``years`` is ``theta * years``.

    Args:
        theta: Draws of the failure rate per machine-year.
        years: Length of the contract in years.
        repair: Cost of one repair.
        price: Price of the service contract for one machine.

    Returns:
        The expected cost of repairs without a contract, and the probability that it exceeds ``price``.
    """
    cost = repair * years * np.asarray(theta)
    return float(cost.mean()), float(np.mean(cost > price))


def prior_failures(
    shape: float, rate: float, exposure: float, upper: int, generator: np.random.Generator, draws: int = 20000
) -> np.ndarray:
    """Share of prior predictive draws for each number of failures in a pilot, from zero to ``upper``.

    Args:
        shape: Shape of the Gamma prior.
        rate: Rate of the Gamma prior.
        exposure: Machine-years of the pilot.
        upper: Largest number of failures to report.
        generator: Source of the draws.
        draws: Number of prior predictive draws.

    Returns:
        Array of length ``upper + 1`` with the share of draws for each count; larger counts are not reported.
    """
    theta = generator.gamma(shape, 1.0 / rate, draws)
    counts = generator.poisson(theta * exposure)
    return np.bincount(counts[counts <= upper], minlength=upper + 1) / draws


def count_shares(counts: np.ndarray, upper: int) -> np.ndarray:
    """Share of predictive draws for each number of failures, from zero to ``upper``, from the draws of PyMC.

    Args:
        counts: Simulated numbers of failures, such as ``pm.sample_prior_predictive`` or
            ``pm.sample_posterior_predictive`` return for the observed variable.
        upper: Largest number of failures to report.

    Returns:
        Array of length ``upper + 1`` with the share of draws for each count; larger counts are not reported.

    Raises:
        ValueError: If there are no draws or ``upper`` is negative.
    """
    values = np.asarray(counts).astype(int).ravel()
    if values.size == 0 or upper < 0:
        raise ValueError("there must be draws and a non-negative upper count")
    return np.bincount(values[values <= upper], minlength=upper + 1) / values.size


def exact_probability(shape: float, rate: float, years: float) -> float:
    """Exact probability of failure within ``years`` under a Gamma posterior, from its closed form.

    The mean of ``1 - exp(-theta * years)`` over a Gamma(shape, rate) is ``1 - (rate / (rate + years)) ** shape``.

    Args:
        shape: Posterior shape.
        rate: Posterior rate.
        years: Time of interest in years.

    Returns:
        The probability of failing within ``years``.
    """
    return float(1.0 - (rate / (rate + years)) ** shape)


def decision_tiles_data(rows: list[dict]) -> tuple[pd.DataFrame, dict[tuple[str, str], str]]:
    """The wide table and the printed labels of the decision figure, from one record for each prior.

    Args:
        rows: Records with ``prior``, ``median``, ``low``, ``high``, ``p1``, ``p3``, ``cost`` and ``probability``.

    Returns:
        The table indexed by prior, and the labels that replace a bare number: the median life with its interval.
    """
    frame = pd.DataFrame(rows).set_index("prior")
    labels = {
        ("median", prior): f"{r['median']:.1f} ({r['low']:.1f} to {r['high']:.1f})" for prior, r in frame.iterrows()
    }
    return frame, labels  # ty: ignore[invalid-explicit-return]


def exact_rate_interval(failures: int, exposure: float, level: float = 0.9) -> tuple[float, float]:
    """Exact central interval of a Poisson rate from the failures of a pilot, by the method of Garwood (1936).

    The bounds invert the Poisson distribution: the lower bound is the rate at which seeing ``failures`` or more has
    probability ``(1 - level) / 2``, the upper bound the rate at which seeing ``failures`` or fewer has that
    probability. Both are quantiles of chi-squared distributions, so no sampling is needed.

    Args:
        failures: Number of failures in the pilot.
        exposure: Machine-years of the pilot.
        level: Coverage of the interval, between 0 and 1.

    Returns:
        The lower and upper bound of the failure rate per machine-year; the lower bound is zero when nothing failed.

    Raises:
        ValueError: If the exposure is not positive, the failures are negative or the level is outside (0, 1).
    """
    if exposure <= 0 or failures < 0:
        raise ValueError("the exposure must be positive and the failures cannot be negative")
    if not 0.0 < level < 1.0:
        raise ValueError("the level must lie between 0 and 1")
    tail = (1.0 - level) / 2.0
    lower = 0.0 if failures == 0 else stats.chi2.ppf(tail, 2 * failures) / (2.0 * exposure)
    upper = stats.chi2.ppf(1.0 - tail, 2 * failures + 2) / (2.0 * exposure)
    return float(lower), float(upper)


def repair_quantiles(theta: np.ndarray, years: float, repair: float, count: int = 100) -> np.ndarray:
    """Equally likely values of the repair cost over the contract period, for a quantile dotplot.

    The cost is ``repair * years * theta``. Quantile ``i`` is taken at probability ``(i + 0.5) / count``, so that each
    value stands for the same share of the posterior, and ``k`` of ``count`` values above a price read as the
    probability ``k / count`` that repairs cost more than the price.

    Args:
        theta: Draws of the failure rate per machine-year.
        years: Length of the contract in years.
        repair: Cost of one repair.
        count: Number of values to return.

    Returns:
        The ``count`` quantiles of the cost, in increasing order.

    Raises:
        ValueError: If ``count`` is not positive.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    probabilities = (np.arange(count) + 0.5) / count
    return np.quantile(repair * years * np.asarray(theta, dtype=float), probabilities)
