"""What a test that stops early does to a quoted life: the bias of three ways to use the cells that are still running.

A batch of ``n`` cells is tested and the test stops at a cycle. The cells that failed have a life and the others only a
lower bound. Three estimates of the life that 10% of the cells fall short of, the B10 life of reliability engineering,
use these records:

* ``drop``: fit the lives of the cells that failed and ignore the others, which keeps only the fast cells and so
  understates the life;
* ``stop_as_failure``: treat the cycle of the stop as the life of every running cell, which piles lives up at the stop,
  makes them look alike and so puts the B10 life too close to the stop;
* ``censored``: fit the Weibull distribution by maximum likelihood with the running cells as censored records, the
  survival function at the stop in place of the density.

The study draws batches from a Weibull distribution whose B10 life is known, so the bias of each estimate is measured
against the truth and not against another estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize

METHODS = ("drop", "stop_as_failure", "censored")


def weibull_quantile(shape: float | np.ndarray, scale: float | np.ndarray, p: float = 0.1) -> np.ndarray:
    """Life that a share ``p`` of the cells fall short of, ``scale * (-log(1 - p)) ** (1 / shape)``.

    Args:
        shape: Weibull shape.
        scale: Weibull scale, in cycles.
        p: Share of failures, between 0 and 1; 0.1 gives the B10 life.

    Returns:
        The quantile, in cycles.

    Raises:
        ValueError: If ``p`` is outside (0, 1).
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie in (0, 1)")
    return np.asarray(scale, float) * (-np.log1p(-p)) ** (1.0 / np.asarray(shape, float))


def fit_weibull(time: np.ndarray, event: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood shape and scale of a Weibull distribution from records with right censoring.

    A record with ``event`` true contributes the log density at its time and a censored record the log survival
    function, ``-(time / scale) ** shape``.

    Args:
        time: Cycle of the failure or of the stop, positive.
        event: 1 where the failure was seen and 0 where the record is censored.

    Returns:
        The shape and the scale, in the units of ``time``.

    Raises:
        ValueError: If there are no failures or a time is not positive.
    """
    time = np.asarray(time, float)
    event = np.asarray(event, float)
    if event.sum() < 1:
        raise ValueError("at least one failure is needed")
    if np.any(time <= 0):
        raise ValueError("times must be positive")
    log_time = np.log(time)

    def negative(parameters: np.ndarray) -> float:
        log_shape, log_scale = parameters
        shape = np.exp(log_shape)
        z = np.exp(shape * (log_time - log_scale))
        return float(-(event * (log_shape - log_scale + (shape - 1.0) * (log_time - log_scale))).sum() + z.sum())

    start = np.array([np.log(2.0), np.log(time.mean())])
    result = optimize.minimize(negative, start, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    return float(np.exp(result.x[0])), float(np.exp(result.x[1]))


def bias_study(
    cells: int,
    shape: float,
    scale: float,
    stops: tuple[float, ...],
    repeats: int = 2000,
    seed: int = 0,
    p: float = 0.1,
    min_failures: int = 3,
) -> pd.DataFrame:
    """Median estimate of the B10 life by each method over many simulated batches that stop at a cycle.

    A batch with fewer than ``min_failures`` failures at a stop is not used for any method, since a Weibull fit needs
    failures to exist; the share of batches that remain is part of the answer, because at an early stop most batches
    have none.

    Args:
        cells: Number of cells in a batch.
        shape: Weibull shape of the true lives.
        scale: Weibull scale of the true lives, in cycles.
        stops: Cycles at which the test stops.
        repeats: Number of simulated batches for each stop.
        seed: Seed of the generator.
        p: Share of failures that defines the life, 0.1 for B10.
        min_failures: Fewest failures for a batch to be used.

    Returns:
        One row for each stop and method with ``truth``, ``usable`` (share of batches used), ``median`` estimate,
        ``above`` (share of used batches whose estimate exceeds the truth) and ``bias`` (median minus truth).

    Raises:
        ValueError: If ``cells`` is smaller than ``min_failures``.
    """
    if cells < min_failures:
        raise ValueError("a batch needs at least min_failures cells")
    generator = np.random.default_rng(seed)
    truth = float(weibull_quantile(shape, scale, p))
    rows = []
    for stop in stops:
        estimates: dict[str, list[float]] = {method: [] for method in METHODS}
        for _ in range(repeats):
            lives = scale * generator.weibull(shape, cells)
            failed = lives <= stop
            if failed.sum() < min_failures:
                continue
            seen = np.minimum(lives, stop)
            fits = {
                "drop": fit_weibull(lives[failed], np.ones(int(failed.sum()))),
                "stop_as_failure": fit_weibull(seen, np.ones(cells)),
                "censored": fit_weibull(seen, failed.astype(float)),
            }
            for method, (fitted_shape, fitted_scale) in fits.items():
                estimates[method].append(float(weibull_quantile(fitted_shape, fitted_scale, p)))
        for method, values in estimates.items():
            array = np.asarray(values)
            rows.append(
                {
                    "stop": stop,
                    "method": method,
                    "truth": truth,
                    "usable": array.size / repeats,
                    "median": float(np.median(array)) if array.size else np.nan,
                    "above": float((array > truth).mean()) if array.size else np.nan,
                    "bias": float(np.median(array) - truth) if array.size else np.nan,
                }
            )
    return pd.DataFrame(rows)
