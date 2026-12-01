"""Figures of the onset of the rains: the onsets of each region, their relation to the dipole and the planting decision.

Each function takes tidy frames and returns one Lets-Plot panel at 440 by 300 pixels, in the colours of the site: blue
for the subject, slate for references, and orange for what to notice, here the seasons in which no onset came before the
window closed.
"""

from __future__ import annotations

from lets_plot import (
    aes,
    element_blank,
    facet_wrap,
    geom_bar,
    geom_blank,
    geom_hline,
    geom_line,
    geom_point,
    geom_rect,
    geom_segment,
    geom_vline,
    ggplot,
    guide_legend,
    guides,
    labs,
    position_jitter,
    scale_color_manual,
    scale_linetype_manual,
    scale_size_manual,
    scale_x_continuous,
    scale_y_continuous,
    scale_y_discrete,
    theme,
)
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from bayes.climate.onset import WINDOW_DAYS as WINDOW

from .hierarchy import label, tint
from .theme import BLUE, GREY, INK, ORANGE, SLATE, canvas, columns, site_theme


def onsets(table: pd.DataFrame):  # noqa: ANN201
    """The onset of every season of each region as one row of hollow points, with the mean and the seasons without one.

    Regions are ordered by the mean onset of their confirmed seasons, the latest at the bottom, where the seasons
    without an onset gather beside the axis. A season without an
    onset is drawn in orange at the end of the window, since all that is known is that the onset lies beyond it.

    Args:
        table: Rows with ``region``, ``onset`` (days from 1 November, ``NaN`` without one) and ``event``.

    Returns:
        The figure.
    """
    seen = table[table["event"]]
    order = list(seen.groupby("region")["onset"].mean().sort_values(ascending=False).index)
    means = seen.groupby("region", as_index=False)["onset"].mean()
    missed = table[~table["event"]].assign(onset=float(WINDOW))
    counts = table.groupby("region")["event"].agg(total="size", seen="sum").reindex(order)
    counts = counts[counts["total"] > counts["seen"]]  # a label only where there is something to notice
    notes = pd.DataFrame(
        {
            "x": WINDOW + 14.0,
            "y": list(counts.index),
            "label": [f"{int(row.total - row.seen)} of {int(row.total)}" for row in counts.itertuples()],
        }
    )
    plot = (
        ggplot(seen, aes("onset", "region"))
        + geom_vline(xintercept=WINDOW, color=SLATE, linetype="dotted", size=0.6)
        + geom_point(
            color=SLATE,
            shape=21,
            fill="white",
            size=2.2,
            stroke=0.8,
            position=position_jitter(width=0.0, height=0.14, seed=7),
        )
        + geom_point(aes("onset", "region"), data=means, color=BLUE, size=4.5, inherit_aes=False)
    )
    if len(missed):
        plot += geom_point(
            aes("onset", "region"),
            data=missed,
            color=ORANGE,
            shape=21,
            fill="white",
            size=2.6,
            stroke=1.2,
            position=position_jitter(width=0.0, height=0.14, seed=11),
            inherit_aes=False,
        )
    return (
        plot
        + (label(notes, ORANGE, size=5.0) if len(notes) else geom_blank())
        + scale_y_discrete(limits=order)
        + scale_x_continuous(limits=[0, WINDOW + 30.0], breaks=[1, 30, 60, 92])
        + labs(x="Onset day (1 November is day 1)", y="")
        + site_theme()
        + canvas(440, 300)
    )


def relation(points: pd.DataFrame, line: pd.DataFrame | None = None, mark: pd.DataFrame | None = None):  # noqa: ANN201
    """The onset day of each season against the dipole index, one panel for each region, with the fitted median onset.

    Args:
        points: Rows with ``region``, ``dmi``, ``onset`` (the day, 1 November being day 1, and the end of the window
            for a censored season) and ``event``.
        line: Rows with ``region``, ``dmi`` and ``median`` of the fitted median onset day, or ``None`` to draw the
            points alone, before a model is fitted.
        mark: Rows with ``region``, ``dmi``, ``onset`` and ``label`` of a season to ring and name, such as the season
            of the story of the post, or ``None`` for no mark.

    Returns:
        The figure.
    """
    seen, missed = points[points["event"]], points[~points["event"]]
    plot = (
        ggplot()
        + geom_hline(yintercept=WINDOW, color=SLATE, linetype="dotted", size=0.5)
        + geom_vline(xintercept=0.0, color=GREY, size=0.5)
        + geom_point(aes("dmi", "onset"), data=seen, color=INK, shape=21, fill="white", size=1.6, stroke=0.6)
    )
    if len(missed):
        plot += geom_point(aes("dmi", "onset"), data=missed, color=ORANGE, shape=21, fill="white", size=1.8, stroke=0.9)
    if line is not None:
        plot += geom_line(aes("dmi", "median"), data=line, color=BLUE, size=1.3)
    if mark is not None and len(mark):
        plot += geom_point(aes("dmi", "onset"), data=mark, color=BLUE, shape=21, fill="white", size=3.6, stroke=1.6)
        named = mark.assign(x=mark["dmi"], y=mark["onset"] - 13.0)[
            ["region", "x", "y", "label"]
        ]  # below the ring, clear of the orange
        plot += label(named, BLUE, hjust=0.5, size=5.0)
    return (
        plot
        + facet_wrap("region", ncol=columns(3, 2))
        + scale_y_continuous(limits=[0, WINDOW + 4.0], breaks=[1, 30, 60, 92])
        + labs(x="Dipole index", y="Onset day (1 = 1 Nov)")
        + site_theme()
        + canvas(660, 380, 6, 3, 2)
    )


def loss_curve(days: np.ndarray, curve: np.ndarray, best: dict[str, float]):  # noqa: ANN201
    """The expected loss of planting on each day, with the best day, the days nearly as good and the median onset.

    Args:
        days: Candidate planting days.
        curve: Expected loss of each day.
        best: The output of :func:`bayes.climate.decision.optimal_day` without its curve: ``day``, ``loss``,
            ``plateau_from``, ``plateau_to`` and ``median``.

    Returns:
        The figure.
    """
    frame = pd.DataFrame({"day": days, "loss": curve})
    top = float(np.max(curve))
    band = pd.DataFrame({"lower": [best["plateau_from"]], "upper": [best["plateau_to"]], "bottom": [0.0], "top": [top]})
    notes = pd.DataFrame(
        {
            "x": [best["median"], best["day"]],
            "y": [0.97 * top, best["loss"] - 0.1 * top],
            "label": ["Median onset", "Least loss"],
        }
    )
    return (
        ggplot()
        + geom_rect(
            aes(xmin="lower", xmax="upper", ymin="bottom", ymax="top"),
            data=band,
            fill=tint(SLATE, 0.88),
            color="rgba(0,0,0,0)",
            inherit_aes=False,
        )
        + geom_vline(xintercept=best["median"], color=SLATE, linetype="dashed", size=0.7)
        + geom_line(aes("day", "loss"), data=frame, color=BLUE, size=1.7)
        + geom_point(
            aes("day", "loss"),
            data=pd.DataFrame({"day": [best["day"]], "loss": [best["loss"]]}),
            color=SLATE,
            shape=21,
            fill="white",
            size=4.0,
            stroke=1.3,
        )
        + label(notes.iloc[[0]], SLATE, hjust=1.1, size=5.0)
        + label(notes.iloc[[1]], BLUE, hjust=0.5, size=5.0)
        + scale_x_continuous(limits=[float(np.min(days)), float(np.max(days))], breaks=[1, 30, 60, 92])
        + scale_y_continuous(limits=[0.0, top * 1.02])
        + labs(x="Planting day (1 November is day 1)", y="Expected loss")
        + site_theme()
        + canvas(440, 300)
    )


def densities(draws: dict[str, np.ndarray], reach: float = 150.0):  # noqa: ANN201
    """The distribution of the onset day for two cases, with the day on which the window closes.

    The first case is the subject, in blue and solid, and the second a dashed slate comparison. The share of each case
    that falls after the window is written beside its curve.

    Args:
        draws: Draws of the onset day for each case, the subject first; exactly two cases.
        reach: Last day shown.

    Returns:
        The figure.

    Raises:
        ValueError: If there are not exactly two cases.
    """
    if len(draws) != 2:
        raise ValueError("densities draws the subject and one comparison")
    grid = np.linspace(0.0, reach, 300)
    names = list(draws)
    curves = pd.concat(
        [pd.DataFrame({"x": grid, "y": gaussian_kde(values)(grid), "case": name}) for name, values in draws.items()]
    )
    peak = float(curves["y"].max())
    after = {name: float((np.asarray(values) > WINDOW).mean()) for name, values in draws.items()}
    notes = pd.DataFrame(
        {
            "x": [WINDOW + 4.0, WINDOW + 4.0],
            "y": [0.88 * peak, 0.76 * peak],
            "label": [f"{after[name]:.0%} after the window" for name in names],
        }
    )
    plot = (
        ggplot(curves, aes("x", "y", color="case", linetype="case", size="case"))
        + geom_vline(xintercept=WINDOW, color=SLATE, linetype="dotted", size=0.6)
        + geom_line()
    )
    return (
        plot
        + label(notes.iloc[[0]], BLUE, size=5.0)
        + label(notes.iloc[[1]], SLATE, size=5.0)
        + scale_color_manual(values={names[0]: BLUE, names[1]: SLATE})
        + scale_linetype_manual(values={names[0]: "solid", names[1]: "dashed"})
        + scale_size_manual(values={names[0]: 1.6, names[1]: 1.0})
        + scale_x_continuous(limits=[0.0, reach], breaks=[0, 30, 60, 92, 120])
        + labs(x="Onset day (1 November is day 1)", y="")
        + site_theme()
        + theme(
            legend_position="bottom",
            legend_title=element_blank(),
            axis_line_y=element_blank(),
            axis_text_y=element_blank(),
            axis_ticks_y=element_blank(),
        )
        + guides(color=guide_legend(nrow=1), linetype=guide_legend(nrow=1), size=guide_legend(nrow=1))
        + canvas(440, 300)
    )


def censoring_check(frame: pd.DataFrame):  # noqa: ANN201
    """The simulated number of seasons without an onset in each region, with the number observed.

    One panel for each region on its own scales, because Dodoma has a wide range and Rukwa a narrow one. The bars are
    the probability that the fitted model gives to each count, and the orange hollow point just under the axis is the
    count in the record: the check passes where the point lies under the bulk of the bars.

    Args:
        frame: Rows with ``region``, ``count``, ``probability`` and ``observed``, as from
            :func:`bayes.climate.onset_model.censored_distribution`.

    Returns:
        The figure.
    """
    peak = frame.groupby("region")["probability"].transform("max")
    marks = frame.assign(drop=-0.07 * peak).drop_duplicates("region")
    marks = marks.assign(count=marks["observed"], probability=marks["drop"])  # just below zero, so the axis makes room
    return (
        ggplot(frame, aes("count", "probability"))
        + geom_bar(stat="identity", width=0.8, fill=tint(BLUE, 0.45), color="rgba(0,0,0,0)")
        + geom_point(
            aes("count", "probability"),
            data=marks,
            color=ORANGE,
            shape=21,
            fill="white",
            size=4.2,
            stroke=1.5,
            inherit_aes=False,
        )
        + facet_wrap("region", ncol=columns(3, 2), scales="free")
        + labs(x="Seasons without an onset, of 44", y="Probability")
        + site_theme()
        + canvas(660, 380, 6, 3, 2)
    )
