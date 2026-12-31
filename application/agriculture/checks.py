"""Checks of a probabilistic forecast, after the calibration chapter of Book 2: reliability, coverage and skill.

The unit of every comparison is the season, because the six regions of a season share one ocean and are not
independent trials. Each function takes the scores of the leave-one-season-out run and uses nothing else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from twiga.core.metrics.decision import relative_economic_value_curve


def by_season(scores: pd.DataFrame, column: str) -> pd.DataFrame:
    """Average a score over the regions of each season, one column for each method.

    Args:
        scores: The output of ``leave_one_season_out`` with a ``method`` and a ``season`` column.
        column: The score to average.

    Returns:
        A frame indexed by season with one column for each method.
    """
    return scores.groupby(["season", "method"])[column].mean().unstack("method")


def bootstrap_skill(
    score: np.ndarray, reference: np.ndarray, seed: int = 0, draws: int = 10000, level: float = 0.9
) -> tuple[float, float, float]:
    """Skill ``1 - mean(score) / mean(reference)`` with a bootstrap interval over seasons.

    Args:
        score: The score of the forecast in each season.
        reference: The score of the reference in the same seasons.
        seed: Seed of the resampling.
        draws: Number of bootstrap samples.
        level: Coverage of the interval.

    Returns:
        The skill, and the lower and upper end of the interval.

    Raises:
        ValueError: If the arrays differ in length or are empty.
    """
    score, reference = np.asarray(score, dtype=float), np.asarray(reference, dtype=float)
    if score.shape != reference.shape or score.size == 0:
        raise ValueError("the scores must be non-empty and of the same length")
    picks = np.random.default_rng(seed).integers(0, score.size, size=(draws, score.size))
    boot = 1.0 - score[picks].mean(axis=1) / reference[picks].mean(axis=1)
    margin = (1.0 - level) / 2.0
    return 1.0 - score.mean() / reference.mean(), float(np.quantile(boot, margin)), float(np.quantile(boot, 1 - margin))


def brier_decomposition(probability: np.ndarray, event: np.ndarray, edges: np.ndarray) -> dict[str, float]:
    """Reliability, resolution and uncertainty of the Brier score for forecasts grouped in bins of the probability.

    The score equals ``reliability - resolution + uncertainty`` up to the spread of the probabilities inside a bin
    (Murphy, 1973).

    Args:
        probability: Forecast probabilities.
        event: Outcomes, 0 or 1.
        edges: Increasing edges of the bins, the last one above every probability.

    Returns:
        ``brier`` (exact), ``reliability``, ``resolution``, ``uncertainty`` and ``rate`` of the event.
    """
    probability, event = np.asarray(probability, dtype=float), np.asarray(event, dtype=float)
    rate = float(event.mean())
    which = np.digitize(probability, edges) - 1
    reliability = resolution = 0.0
    for index in range(len(edges) - 1):
        members = which == index
        if members.any():
            reliability += members.sum() * (probability[members].mean() - event[members].mean()) ** 2
            resolution += members.sum() * (event[members].mean() - rate) ** 2
    return {
        "brier": float(np.mean((probability - event) ** 2)),
        "reliability": reliability / probability.size,
        "resolution": resolution / probability.size,
        "uncertainty": rate * (1.0 - rate),
        "rate": rate,
    }


def reliability_points(probability: np.ndarray, event: np.ndarray, edges: np.ndarray) -> pd.DataFrame:
    """Mean forecast probability and observed frequency in each bin, for a reliability diagram.

    Args:
        probability: Forecast probabilities.
        event: Outcomes, 0 or 1.
        edges: Increasing edges of the bins.

    Returns:
        Rows with ``forecast``, ``observed`` and ``count`` for the bins that hold forecasts.
    """
    probability, event = np.asarray(probability, dtype=float), np.asarray(event, dtype=float)
    which = np.digitize(probability, edges) - 1
    rows = [
        {
            "forecast": probability[which == group].mean(),
            "observed": event[which == group].mean(),
            "count": int((which == group).sum()),
        }
        for group in range(len(edges) - 1)
        if (which == group).any()
    ]
    return pd.DataFrame(rows).reindex(columns=["forecast", "observed", "count"])


def pit_histogram(pit: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Share of the probability integral transform in each of ``bins`` equal intervals; 1 / bins is calibrated.

    Args:
        pit: Values of the transform between 0 and 1.
        bins: Number of intervals.

    Returns:
        Rows with the ``centre`` of each interval and its ``share``.
    """
    counts, edges = np.histogram(np.clip(np.asarray(pit, dtype=float), 0.0, 1.0), bins=bins, range=(0.0, 1.0))
    return pd.DataFrame({"centre": (edges[:-1] + edges[1:]) / 2.0, "share": counts / counts.sum()})


def coverage(scores: pd.DataFrame, level: float = 0.9) -> float:
    """Share of the observed totals that fall inside the central interval of their forecast.

    Args:
        scores: Rows with ``observed``, ``lower`` and ``upper``.
        level: The nominal coverage, used only to name the check in the caller.

    Returns:
        The observed coverage between 0 and 1.
    """
    del level
    return float(((scores["observed"] >= scores["lower"]) & (scores["observed"] <= scores["upper"])).mean())


def strong_dipole(index: pd.Series, quantile: float = 2 / 3) -> pd.Series:
    """Whether each season has a strong dipole, judged by the training seasons of its own fold.

    A season is strong when the absolute index is at or above the ``quantile`` of the absolute index of all the other
    seasons, so that the held-out season does not set its own threshold.

    Args:
        index: The pre-season dipole index, indexed by season.
        quantile: The quantile of the absolute index that separates a strong dipole.

    Returns:
        A boolean for each season.
    """
    magnitude = index.abs()
    return pd.Series(
        [bool(magnitude[season] >= magnitude.drop(season).quantile(quantile)) for season in index.index],
        index=index.index,
    )


def switch(model: pd.Series, reference: pd.Series, strong: pd.Series) -> pd.Series:
    """The score of a forecaster that uses the model in strong seasons and the reference otherwise.

    Args:
        model: Score of the model in each season.
        reference: Score of the reference in each season.
        strong: Whether each season has a strong dipole.

    Returns:
        The score of the switching forecaster in each season.
    """
    return model.where(strong.reindex(model.index), reference)


def skill_table(scores: pd.DataFrame, metric: str, reference: str, seed: int = 0) -> pd.DataFrame:
    """The skill of every method against a reference, with a bootstrap interval over seasons, best first.

    Args:
        scores: The output of ``leave_one_season_out``; for ``"brier"`` the squared error is formed here.
        metric: ``"crps"`` or ``"brier"``.
        reference: The method that the others are compared with.
        seed: Seed of the resampling.

    Returns:
        Rows with ``method``, ``score``, ``skill``, ``lower`` and ``upper`` for the methods other than the reference.

    Raises:
        ValueError: If the metric is not ``"crps"`` or ``"brier"``.
    """
    if metric == "crps":
        per_season = by_season(scores, "crps")
    elif metric == "brier":
        per_season = by_season(scores.assign(error=(scores["probability"] - scores["event"]) ** 2), "error")
    else:
        raise ValueError("the metric must be 'crps' or 'brier'")
    rows = []
    for method in per_season.columns:
        if method != reference:
            skill, lower, upper = bootstrap_skill(per_season[method].to_numpy(), per_season[reference].to_numpy(), seed)
            rows.append(
                {
                    "method": method,
                    "score": float(per_season[method].mean()),
                    "skill": skill,
                    "lower": lower,
                    "upper": upper,
                }
            )
    return pd.DataFrame(rows).sort_values("skill", ascending=False, ignore_index=True)


def gain_by_season(scores: pd.DataFrame, method: str, reference: str, index: pd.Series) -> pd.DataFrame:
    """The gain in CRPS of a method over a reference in each season, with the dipole index of the season.

    Args:
        scores: The output of ``leave_one_season_out``.
        method: The forecaster.
        reference: The reference.
        index: The pre-season dipole index, indexed by season.

    Returns:
        Rows with ``season``, ``dmi``, ``gain`` (reference minus method, so positive favours the method) and ``strong``.
    """
    table = by_season(scores, "crps")
    frame = pd.DataFrame({"gain": table[reference] - table[method], "dmi": index.reindex(table.index)})
    frame["strong"] = strong_dipole(index).reindex(table.index)
    return frame.rename_axis("season").reset_index()


def switched_forecasts(scores: pd.DataFrame, method: str, reference: str, strong: pd.Series) -> pd.DataFrame:
    """The forecasts of the switching rule: those of the method in strong seasons and of the reference in the others.

    Args:
        scores: The output of ``leave_one_season_out``.
        method: The forecaster used in strong seasons.
        reference: The forecaster used in the other seasons.
        strong: Whether each season has a strong dipole, indexed by season.

    Returns:
        The rows of both methods that the rule uses, with ``method`` set to ``"Switched"``.
    """
    chosen = scores[scores["season"].map(strong).astype(bool) & (scores["method"] == method)]
    others = scores[~scores["season"].map(strong).astype(bool) & (scores["method"] == reference)]
    return pd.concat([chosen, others], ignore_index=True).assign(method="Switched")


def _value(
    probability: pd.Series, event: pd.Series, ratios: np.ndarray, reference_rate: float | None = None
) -> np.ndarray:
    """Relative economic value at each cost-loss ratio (twiga ``relative_economic_value_curve``).

    Args:
        probability: Forecast probability of the event for each observation.
        event: Whether the event occurred.
        ratios: Cost-loss ratios between 0 and 1.
        reference_rate: Event rate of the climatological decision; ``None`` uses the rate of the scored rows.

    Returns:
        The value at each ratio.
    """
    return relative_economic_value_curve(probability.to_numpy(), event.to_numpy().astype(bool), ratios, reference_rate)[
        1
    ]


def value_frame(scores: pd.DataFrame, ratios: np.ndarray, reference_rate: float | None = None) -> pd.DataFrame:
    """Relative economic value of the probabilities of each method for a range of cost-loss ratios.

    Args:
        scores: Rows with ``method``, ``probability`` and ``event``.
        ratios: Cost-loss ratios between 0 and 1.
        reference_rate: Event rate of the training seasons for the climatological decision. Without it the rate of the
            scored seasons is used, which is known only afterwards and favours the reference.

    Returns:
        Rows with ``method``, ``ratio`` and ``value``.
    """
    parts = [
        pd.DataFrame(
            {
                "ratio": ratios,
                "value": _value(rows["probability"], rows["event"], ratios, reference_rate),
                "method": name,
            }
        )
        for name, rows in scores.groupby("method", sort=False)
    ]
    return pd.concat(parts, ignore_index=True)[["method", "ratio", "value"]]


def bootstrap_value(
    forecasts: pd.DataFrame,
    ratios: np.ndarray,
    seed: int = 0,
    draws: int = 500,
    level: float = 0.9,
    reference_rate: float | None = None,
) -> pd.DataFrame:
    """Median and interval of the relative economic value, from resampling whole seasons.

    Args:
        forecasts: Rows of one method with ``season``, ``probability`` and ``event``.
        ratios: Cost-loss ratios between 0 and 1.
        seed: Seed of the resampling.
        draws: Number of bootstrap samples.
        level: Coverage of the interval.
        reference_rate: Event rate of the training seasons, held fixed in every resample; ``None`` uses the rate of each
            resample.

    Returns:
        Rows with ``ratio``, ``median``, ``lower`` and ``upper``.
    """
    seasons_list = np.sort(forecasts["season"].unique())
    groups = dict(iter(forecasts.groupby("season")))  # a groupby has a keys attribute, so dict() alone fails
    picks = np.random.default_rng(seed).integers(0, len(seasons_list), size=(draws, len(seasons_list)))
    values = []
    for pick in picks:
        resampled = pd.concat([groups[seasons_list[k]] for k in pick])
        values.append(_value(resampled["probability"], resampled["event"], ratios, reference_rate))
    values = np.array(values)
    margin = 100 * (1.0 - level) / 2.0
    lower, median, upper = np.nanpercentile(values, [margin, 50, 100 - margin], axis=0)
    return pd.DataFrame({"ratio": ratios, "median": median, "lower": lower, "upper": upper})
