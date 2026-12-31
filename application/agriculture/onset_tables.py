"""Tables of the agriculture series in the style of the book, each built from the data that its text quotes.

A table of the series is made here and shown with ``display`` in a notebook cell, so that no number of a table is typed
by hand. Every function returns a finished ``GT`` object through :func:`bayes.plot.tables.themed_gt`.
"""

from __future__ import annotations

from great_tables import GT
import numpy as np
import pandas as pd

from application.agriculture import decision, onset_model as om
from bayes import conjugate
from bayes.plot.tables import themed_gt

MINUS = "−"


def _signed(value: float, digits: int = 3) -> str:
    """A number with a true minus sign, so that a column of signed values aligns."""
    text = f"{value:.{digits}f}"
    return text.replace("-", MINUS)


def _interval(low: float, high: float, digits: int = 3) -> str:
    return f"{_signed(low, digits)} to {_signed(high, digits)}"


def regional_summary(table: pd.DataFrame, days: np.ndarray) -> pd.DataFrame:
    """The planting day of least loss of each region under its climatology, as numbers.

    Args:
        table: Rows with ``region``, ``time`` and ``event``, one for each region and season.
        days: Candidate planting days, increasing.

    Returns:
        One row for each region with ``region``, ``median``, ``best_day``, ``plateau_from``, ``plateau_to`` and
        ``after_window``, the share of seasons without an onset.
    """
    rows = []
    for region, group in table.groupby("region"):
        outcomes = np.where(group["event"], group["time"], np.inf).astype(float)
        result = decision.optimal_day(outcomes, days)
        rows.append(
            {
                "region": region,
                "median": float(result["median"]),
                "best_day": float(result["day"]),
                "plateau_from": float(result["plateau_from"]),
                "plateau_to": float(result["plateau_to"]),
                "after_window": float(np.isinf(outcomes).mean()),
            }
        )
    return pd.DataFrame(rows)


def regional_climatology(table: pd.DataFrame, days: np.ndarray) -> GT:
    """The planting day of least loss of each region under its climatology, as a table.

    Args:
        table: Rows with ``region``, ``time`` and ``event``, one for each region and season.
        days: Candidate planting days, increasing.

    Returns:
        The table of the median onset, the best day, the days within 5% of the least loss and the share of seasons
        without an onset, one row for each region.
    """
    summary = regional_summary(table, days)
    frame = pd.DataFrame(
        {
            "Region": summary["region"],
            "Median onset": summary["median"].map("{:.1f}".format),
            "Best day": summary["best_day"].map("{:.0f}".format),
            "Days within 5%": [
                f"{lower:.0f} to {upper:.0f}"
                for lower, upper in zip(summary["plateau_from"], summary["plateau_to"], strict=True)
            ],
            "After the window": summary["after_window"].map("{:.1%}".format),
        }
    )
    return themed_gt(
        GT(frame).cols_align("right", columns=list(frame.columns[1:])).cols_align("left", columns=["Region"])
    )


def slope_update_frame(
    table: pd.DataFrame, priors: dict[str, tuple[float, float]], regions: dict[str, str | None]
) -> pd.DataFrame:
    """The conjugate update of the slope of the log onset day on the dipole, as numbers.

    Args:
        table: Rows with ``region``, ``season``, ``time``, ``event`` and ``dmi``.
        priors: For each prior name, the mean and the standard deviation of its normal distribution.
        regions: For each label, the region to use, or ``None`` for all regions.

    Returns:
        One row for each set of regions and prior with ``data``, ``points``, ``prior``, ``centre``, ``spread`` (the
        prior), ``least_squares``, ``mean``, ``sd`` (the posterior) and ``prior_share``.
    """
    rows = []
    for label, region in regions.items():
        x_in, y_in = om.confirmed_pairs(table, region)
        for name, (centre, spread) in priors.items():
            update = conjugate.slope_update(x_in, y_in, centre, spread)
            rows.append(
                {
                    "data": label,
                    "points": update.points,
                    "prior": name,
                    "centre": centre,
                    "spread": spread,
                    "least_squares": update.least_squares,
                    "mean": update.mean,
                    "sd": update.sd,
                    "prior_share": update.prior_share,
                }
            )
    return pd.DataFrame(rows)


def slope_updates(table: pd.DataFrame, priors: dict[str, tuple[float, float]], regions: dict[str, str | None]) -> GT:
    """The conjugate update of the slope of the log onset day on the dipole for each prior, as a table.

    Args:
        table: Rows with ``region``, ``season``, ``time``, ``event`` and ``dmi``.
        priors: For each prior name, the mean and the standard deviation of its normal distribution.
        regions: For each label, the region to use, or ``None`` for all regions.

    Returns:
        The table of the least squares slope, the posterior mean and standard deviation and the share of the posterior
        precision that comes from the prior.
    """
    updates = slope_update_frame(table, priors, regions)
    frame = pd.DataFrame(
        {
            "Data": [f"{d}, {n} onsets" for d, n in zip(updates["data"], updates["points"], strict=True)],
            "Prior": updates["prior"],
            "Least squares": updates["least_squares"].map(_signed),
            "Posterior mean": updates["mean"].map(_signed),
            "Posterior sd": updates["sd"].map("{:.3f}".format),
            "Prior share": updates["prior_share"].map("{:.1%}".format),
        }
    )
    return themed_gt(
        GT(frame).cols_align("right", columns=list(frame.columns[2:])).cols_align("left", columns=["Data", "Prior"])
    )


def survival_priors() -> GT:
    """The priors of the survival model of Part 2 with the reason for each.

    Returns:
        The table of the parameter, its prior and the reason for it, with times in units of 50 days.
    """
    frame = pd.DataFrame(
        [
            (
                "Common slope, physical",
                "Normal(−0.15, 0.15²)",
                "Negative sign from the mechanism of the dipole, and a modest size of 14% earlier onset for one "
                "standard deviation, about 6 days.",
            ),
            (
                "Common slope, weak",
                "Normal(0, 0.5²)",
                "Centred on no effect and wide, so that the data decide. It is the comparison for the first.",
            ),
            (
                "Weibull shape",
                "LogNormal(log 2.5, 0.4²)",
                "Positive, with 90% of its mass from 1.3 to 4.8. A shape of 2.5 gives a coefficient of variation "
                "of 0.43.",
            ),
            (
                "Level of the log scale",
                "Normal(log 0.8, 0.5²)",
                "A scale of 40 days at the centre and 18 to 91 days at 90%, which covers most of the window.",
            ),
            (
                "Spread of the slopes",
                "HalfNormal(0.15)",
                "Weakly informative for a group-level spread with six regions.",
            ),
            (
                "Spread of the levels",
                "HalfNormal(0.3)",
                "The same reason, on a log scale where 0.3 is a difference of about a third.",
            ),
            (
                "Season scale",
                "HalfNormal(0.3)",
                "The same reason. It enters in the section on dependence between regions.",
            ),
            (
                "Offsets of the hierarchy",
                "Normal(0, 1)",
                "Standardised offsets of the non-centred form.",
            ),
        ],
        columns=["Parameter", "Prior", "Reason"],  # ty: ignore[invalid-argument-type]
    )
    return themed_gt(GT(frame).cols_align("left"))


def refits(report: pd.DataFrame) -> GT:
    """The folds that failed the diagnostics of the first pass, with the diagnostics before and after the refit.

    Args:
        report: Rows with ``season`` and the columns ``divergences``, ``r_hat`` and ``ess`` with the suffixes
            ``_first`` and ``_refit``, as stored with the folds.

    Returns:
        The table with one row for each refitted season and a spanner for each pass.
    """
    frame = pd.DataFrame(
        {
            "season": report["season"].astype(str),
            "d1": [f"{int(value):,}" for value in report["divergences_first"]],
            "r1": [f"{value:.3f}" for value in report["r_hat_first"]],
            "e1": [f"{round(value):,}" for value in report["ess_first"]],
            "d2": [f"{int(value):,}" for value in report["divergences_refit"]],
            "r2": [f"{value:.3f}" for value in report["r_hat_refit"]],
            "e2": [f"{round(value):,}" for value in report["ess_refit"]],
        }
    )
    labels = {"season": "Season held out", "d1": "Divergences", "r1": "R̂", "e1": "Bulk ESS"}
    labels.update({"d2": "Divergences", "r2": "R̂", "e2": "Bulk ESS"})
    gt = (
        GT(frame)
        .cols_label(**labels)  # ty: ignore[invalid-argument-type]
        .tab_spanner("First pass", columns=["d1", "r1", "e1"])
        .tab_spanner("After the refit", columns=["d2", "r2", "e2"])
        .cols_align("right", columns=["d1", "r1", "e1", "d2", "r2", "e2"])
        .cols_align("left", columns=["season"])
    )
    return themed_gt(gt)


def value_summary(grid: pd.DataFrame, ratios: tuple[float, ...] = (10.0, 30.0, 60.0)) -> GT:
    """The mean losses and the relative value of the forecast at chosen ratios of the cost of a false start.

    Args:
        grid: Rows with ``ratio``, ``climatology_loss``, ``forecast_loss``, ``value``, ``lower`` and ``upper``.
        ratios: The ratios to show.

    Returns:
        The table with one row for each ratio.

    Raises:
        ValueError: If a ratio is not in the grid.
    """
    rows = []
    for ratio in ratios:
        match = grid[np.isclose(grid["ratio"], ratio)]
        if match.empty:
            raise ValueError(f"the ratio {ratio} is not in the grid")
        row = match.iloc[0]
        rows.append(
            {
                "Cost of a false start": f"{ratio:.0f} to 1",
                "Climatology loss": f"{row['climatology_loss']:.2f}",
                "Forecast loss": f"{row['forecast_loss']:.2f}",
                "Relative value": _signed(row["value"]),
                "90% interval": _interval(row["lower"], row["upper"]),
            }
        )
    frame = pd.DataFrame(rows)
    return themed_gt(
        GT(frame)
        .cols_align("right", columns=list(frame.columns[1:]))
        .cols_align("left", columns=["Cost of a false start"])
    )


def advice(guide: pd.DataFrame) -> GT:
    """The planting day of each region after a positive and after a negative dipole.

    Args:
        guide: The result of :func:`application.agriculture.advice.planting_advice`, with ``state`` equal to ``Positive
        dipole`` or ``Negative dipole`` for each region.

    Returns:
        The table with the best day, the band of days within 5% of the least loss and the chance of no onset, a
        spanner for each state.
    """
    parts = []
    for tag, state in (("p", "Positive dipole"), ("n", "Negative dipole")):
        rows = guide[guide["state"] == state].set_index("region")
        parts.append(
            pd.DataFrame(
                {
                    f"{tag}_day": rows["best_day"].map(lambda v: f"{v:.0f}"),
                    f"{tag}_band": [
                        f"{lower:.0f} to {upper:.0f}"
                        for lower, upper in zip(rows["plateau_from"], rows["plateau_to"], strict=True)
                    ],
                    f"{tag}_none": rows["after_window"].map(lambda v: f"{v:.1%}"),
                }
            )
        )
    frame = pd.concat(parts, axis=1).reset_index().rename(columns={"region": "Region"})
    labels = {
        "p_day": "Best day",
        "p_band": "Band",
        "p_none": "No onset",
        "n_day": "Best day",
        "n_band": "Band",
        "n_none": "No onset",
    }
    gt = (
        GT(frame)
        .cols_label(**labels)  # ty: ignore[invalid-argument-type]
        .tab_spanner("Positive dipole", columns=["p_day", "p_band", "p_none"])
        .tab_spanner("Negative dipole", columns=["n_day", "n_band", "n_none"])
        .cols_align("right", columns=list(labels))
        .cols_align("left", columns=["Region"])
    )
    return themed_gt(gt)
