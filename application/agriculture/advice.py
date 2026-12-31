"""Planting advice from the fitted onset model: the day of least expected loss for each region and state of the dipole.

The forecast of a season is a distribution of the onset day, and the advice is the day that minimises the expected loss
over it, with the days that are nearly as good and the chance that the onset comes after the search window. The
advice is as good as the forecast behind it, so it is read together with the test of the forecast on held-out seasons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from application.agriculture import decision, onset_model as om
from application.agriculture.onset import WINDOW_DAYS


def planting_advice(
    idata,
    regions: list[str],
    states: dict[str, float],
    false_start: float = decision.DEFAULT_FALSE_START,
    late_cost: float = decision.DEFAULT_LATE_COST,
    draws: int = 4000,
    seed: int = 0,
) -> pd.DataFrame:
    """The planting day of least expected loss for each region and each state of the standardised dipole index.

    Args:
        idata: A fit of :func:`application.agriculture.onset_model.onset_model` with a slope for each region.
        regions: Names of the regions in the order of the fit.
        states: Label and standardised index (in standard deviations of the index) of each state, for example a
            positive and a negative dipole.
        false_start: Loss of planting before the onset.
        late_cost: Loss for each day of planting after the onset.
        draws: Number of forecast draws for each region and state.
        seed: Seed of the draws.

    Returns:
        One row for each region and state with ``region``, ``state``, ``index``, ``best_day``, ``loss``,
        ``plateau_from``, ``plateau_to`` (the days within the plateau fraction of the least loss), ``median`` (median
        onset) and ``after_window`` (forecast probability that the onset comes after the window).

    Raises:
        ValueError: If there are no regions or no states.
    """
    if not regions or not states:
        raise ValueError("the advice needs at least one region and one state")
    days = np.arange(1.0, WINDOW_DAYS + 1.0)
    generator = np.random.default_rng(seed)
    rows = []
    for number, region in enumerate(regions):
        for label, value in states.items():
            onset = om.predictive(idata, np.array([number]), np.array([value]), generator, draws)[:, 0]
            best = decision.optimal_day(onset, days, false_start, late_cost)
            rows.append(
                {
                    "region": region,
                    "state": label,
                    "index": float(value),
                    "best_day": best["day"],
                    "loss": best["loss"],
                    "plateau_from": best["plateau_from"],
                    "plateau_to": best["plateau_to"],
                    "median": best["median"],
                    "after_window": float((onset > WINDOW_DAYS).mean()),
                }
            )
    return pd.DataFrame(rows)
