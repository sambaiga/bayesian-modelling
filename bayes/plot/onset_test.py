"""Figures of the test of the onset forecast on held-out seasons: skill, calibration, outcomes and value.

Each function takes tidy frames and returns one Lets-Plot panel at 440 by 300 pixels, in the colours of the site: blue
for the forecast, slate for references and for what happened, and orange for what is worse than the reference or for a
season without an onset.
"""

from __future__ import annotations

from lets_plot import (
    aes,
    geom_bar,
    geom_hline,
    geom_line,
    geom_point,
    geom_rect,
    geom_ribbon,
    geom_segment,
    geom_vline,
    ggplot,
    labs,
    scale_fill_manual,
    scale_x_continuous,
    scale_y_continuous,
    scale_y_discrete,
)
import numpy as np
import pandas as pd

from bayes.climate.onset import WINDOW_DAYS as WINDOW

from .hierarchy import label, tint
from .theme import BLUE, ORANGE, SLATE, canvas, site_theme


def skill_by_day(days: np.ndarray, skill: np.ndarray):  # noqa: ANN201
    """Brier skill of the forecast against the climatology on each day of the window, with its best day marked.

    Args:
        days: Days at which the skill was computed.
        skill: Skill on each day, one minus the ratio of the two Brier scores; positive where the forecast is better.

    Returns:
        The figure.
    """
    frame = pd.DataFrame({"day": np.asarray(days, dtype=float), "skill": np.asarray(skill, dtype=float)})
    best = frame.loc[frame["skill"].idxmax()]
    note = pd.DataFrame(
        {"x": [best["day"] + 3.0], "y": [best["skill"]], "label": [f"Day {best['day']:.0f}: {best['skill']:+.2f}"]}
    )
    low, high = float(min(frame["skill"].min(), 0.0)), float(frame["skill"].max())
    return (
        ggplot()
        + geom_hline(yintercept=0.0, color=SLATE, linetype="dashed", size=0.7)
        + geom_line(aes("day", "skill"), data=frame, color=BLUE, size=1.7)
        + geom_point(
            aes("day", "skill"),
            data=pd.DataFrame([best]),
            color=SLATE,
            shape=21,
            fill="white",
            size=4.0,
            stroke=1.3,
        )
        + label(note, BLUE, hjust=0.0, size=5.0)
        + scale_x_continuous(limits=[float(np.min(days)), float(np.max(days)) + 18.0], breaks=[1, 30, 60, 92])
        + scale_y_continuous(limits=[low - 0.02, high + 0.03])
        + labs(x="Day of the window (1 November is day 1)", y="Brier skill against climatology")
        + site_theme()
        + canvas(440, 300)
    )


def pit_ecdf(grid: np.ndarray, difference: np.ndarray, lower: np.ndarray, upper: np.ndarray):  # noqa: ANN201
    """The empirical distribution of the transform values minus the uniform one, inside the band that chance allows.

    A calibrated forecast gives a curve that stays inside the band at every point in 95% of samples. Where the curve is
    above zero, more values fall at or below that point than a uniform distribution gives.

    Args:
        grid: Points on 0 to 1.
        difference: Empirical distribution function minus the uniform one at each point.
        lower: Lower end of the simultaneous band at each point.
        upper: Upper end of the simultaneous band at each point.

    Returns:
        The figure.
    """
    frame = pd.DataFrame({"u": grid, "difference": difference, "lower": lower, "upper": upper})
    reach = float(max(np.max(np.abs(upper)), np.max(np.abs(lower)), np.max(np.abs(difference)))) * 1.18
    note = pd.DataFrame({"x": [0.97], "y": [0.86 * reach], "label": ["Band for a calibrated forecast"]})
    return (
        ggplot()
        + geom_ribbon(aes("u", ymin="lower", ymax="upper"), data=frame, fill=tint(SLATE, 0.84), color="rgba(0,0,0,0)")
        + geom_hline(yintercept=0.0, color=SLATE, linetype="dashed", size=0.7)
        + geom_line(aes("u", "difference"), data=frame, color=BLUE, size=1.7)
        + label(note, SLATE, hjust=1.0, size=5.0)
        + scale_x_continuous(limits=[0.0, 1.0], breaks=[0.0, 0.5, 1.0])
        + scale_y_continuous(limits=[-reach, reach])
        + labs(x="Probability integral transform", y="Empirical minus uniform")
        + site_theme()
        + canvas(440, 300)
    )


def reliability(table: pd.DataFrame):  # noqa: ANN201
    """Observed share against forecast probability for one event, with the diagonal of a reliable forecast.

    Args:
        table: Rows with ``forecast`` (mean probability of a bin), ``observed`` (share of the bin that happened) and
            ``count``.

    Returns:
        The figure.
    """
    diagonal = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    return (
        ggplot()
        + geom_line(aes("x", "y"), data=diagonal, color=SLATE, linetype="dashed", size=0.7)
        + geom_line(aes("forecast", "observed"), data=table, color=BLUE, size=1.4)
        + geom_point(
            aes("forecast", "observed", size="count"), data=table, color=BLUE, shape=21, fill="white", stroke=1.2
        )
        + scale_x_continuous(limits=[0.0, 1.0], breaks=[0.0, 0.5, 1.0])
        + scale_y_continuous(limits=[0.0, 1.0], breaks=[0.0, 0.5, 1.0])
        + labs(x="Forecast probability that the onset has come", y="Observed share")
        + site_theme()
        + canvas(440, 300)
    )


def forecast_outcome(frame: pd.DataFrame):  # noqa: ANN201
    """The forecast interval of every held-out season of one region against the onset that followed.

    Each season is a vertical segment at its dipole index from the 5% to the 95% quantile of its forecast, with the
    median as a mark, and the onset is a hollow point; a season without an onset is orange at the end of the window.

    Args:
        frame: One row for each season with ``dmi``, ``lower``, ``median``, ``upper``, ``time`` and ``event``.

    Returns:
        The figure.
    """
    seen, missed = frame[frame["event"]], frame[~frame["event"]].assign(time=float(WINDOW))
    plot = (
        ggplot()
        + geom_hline(yintercept=WINDOW, color=SLATE, linetype="dotted", size=0.6)
        + geom_segment(aes(x="dmi", xend="dmi", y="lower", yend="upper"), data=frame, color=tint(BLUE, 0.45), size=1.0)
        + geom_point(aes("dmi", "median"), data=frame, color=BLUE, shape=95, size=4.0)
        + geom_point(aes("dmi", "time"), data=seen, color=SLATE, shape=21, fill="white", size=2.2, stroke=0.9)
    )
    if len(missed):
        plot += geom_point(aes("dmi", "time"), data=missed, color=ORANGE, shape=21, fill="white", size=2.6, stroke=1.3)
    top = float(max(frame["upper"].max(), WINDOW))
    return (
        plot
        + scale_y_continuous(limits=[0.0, min(top, 1.6 * WINDOW)], breaks=[1, 30, 60, 92])
        + labs(x="Dipole index of August to October", y="Onset day (1 November is day 1)")
        + site_theme()
        + canvas(440, 300)
    )


def clear_runs(ratio: np.ndarray, clear: np.ndarray) -> list[tuple[float, float]]:
    """The runs of consecutive grid points at which a condition holds, as pairs of first and last value.

    Args:
        ratio: Increasing grid values.
        clear: Whether the condition holds at each grid value.

    Returns:
        One ``(first, last)`` pair for each run of consecutive true values, in order.
    """
    runs, start = [], None
    for position, flag in enumerate(clear):
        if flag and start is None:
            start = position
        if start is not None and (not flag or position == len(clear) - 1):
            end = position if flag else position - 1
            runs.append((float(ratio[start]), float(ratio[end])))
            start = None
    return runs


def value_curve(table: pd.DataFrame, marked: tuple[float, ...] = (10.0, 30.0, 60.0)):  # noqa: ANN201
    """Relative value of the forecast over the climatology across the cost ratio, with its interval as a ribbon.

    The curve shows how the worth of the forecast changes with the cost of a false start in days of delay. The ratios
    that the text quotes are marked, and a bar under the curve spans the ratios at which the interval lies above zero.

    Args:
        table: Rows with ``ratio``, ``value``, ``lower`` and ``upper``, in increasing ratio.
        marked: Ratios to mark with a hollow point and a label.

    Returns:
        The figure.
    """
    frame = table.sort_values("ratio").reset_index(drop=True)
    points = frame[frame["ratio"].isin(marked)].assign(name=lambda rows: [f"{ratio:g} to 1" for ratio in rows["ratio"]])
    notes = pd.DataFrame({"x": points["ratio"], "y": points["upper"] + 0.02, "label": points["name"]})
    floor = float(min(frame["lower"].min(), 0.0)) - 0.045
    plot = (
        ggplot()
        + geom_ribbon(
            aes("ratio", ymin="lower", ymax="upper"), data=frame, fill=tint(BLUE, 0.78), color="rgba(0,0,0,0)"
        )
        + geom_hline(yintercept=0.0, color=SLATE, linetype="dashed", size=0.7)
        + geom_line(aes("ratio", "value"), data=frame, color=BLUE, size=1.7)
        + geom_point(aes("ratio", "value"), data=points, color=BLUE, shape=21, fill="white", size=4.2, stroke=1.4)
        + label(notes, BLUE, hjust=0.5, size=5.0)
    )
    runs = clear_runs(frame["ratio"].to_numpy(), (frame["lower"] > 0.0).to_numpy())
    if runs:
        bars = pd.DataFrame(
            {"x": [run[0] for run in runs], "xend": [run[1] for run in runs], "y": floor, "yend": floor}
        )
        text = pd.DataFrame(
            {"x": [float(np.sqrt(runs[0][0] * runs[-1][1]))], "y": [floor - 0.03], "label": ["Interval above zero"]}
        )
        plot += geom_segment(aes(x="x", xend="xend", y="y", yend="yend"), data=bars, color=BLUE, size=2.2)
        plot += label(text, BLUE, hjust=0.5, size=5.0)
    return (
        plot
        + scale_x_continuous(
            trans="log10",
            breaks=[float(v) for v in (5, 10, 30, 60, 100)],
            limits=[float(frame["ratio"].min()) * 0.9, float(frame["ratio"].max()) * 1.1],
        )
        + scale_y_continuous(limits=[floor - 0.06, float(frame["upper"].max()) + 0.05])
        + labs(x="Cost of a false start", y="Relative value of the forecast")
        + site_theme()
        + canvas(440, 300)
    )


def value_by_region(table: pd.DataFrame):  # noqa: ANN201
    """Relative value of the forecast in each region, ordered, with a region worse than the climatology in orange.

    Args:
        table: Rows with ``region`` and ``value``.

    Returns:
        The figure.
    """
    ordered = table.sort_values("value", ascending=False).reset_index(drop=True)
    ordered["worse"] = ordered["value"] < 0.0
    notes = pd.DataFrame(
        {
            "x": [row.value + (0.012 if row.value >= 0 else -0.012) for row in ordered.itertuples()],
            "y": ordered["region"],
            "label": [f"{row.value:+.2f}" for row in ordered.itertuples()],
        }
    )
    low, high = float(min(ordered["value"].min(), 0.0)), float(ordered["value"].max())
    return (
        ggplot()
        + geom_vline(xintercept=0.0, color=SLATE, linetype="dashed", size=0.7)
        + geom_bar(
            aes(y="region", x="value", fill="worse"),
            data=ordered,
            stat="identity",
            orientation="y",
            width=0.62,
        )
        + scale_fill_manual(values={False: BLUE, True: ORANGE})
        + label(notes[ordered["value"] >= 0], BLUE, hjust=0.0, size=5.0)
        + label(notes[ordered["value"] < 0], ORANGE, hjust=1.0, size=5.0)
        + scale_y_discrete(limits=list(ordered["region"])[::-1])
        + scale_x_continuous(limits=[low - 0.08, high + 0.08])
        + labs(x="Relative value of the forecast at 30 to 1", y="")
        + site_theme()
        + canvas(440, 300)
    )
