"""Figures of the onset of the rains: the onsets of each region, their relation to the dipole and the planting decision.

Each function takes tidy frames and returns one Lets-Plot panel at 440 by 300 pixels, in the colours of the site: blue
for the subject, slate for references, and orange for what to notice, here the seasons in which no onset came before the
window closed.
"""

from __future__ import annotations

from lets_plot import (
    aes,
    facet_wrap,
    geom_blank,
    geom_hline,
    geom_line,
    geom_point,
    geom_vline,
    ggplot,
    labs,
    position_jitter,
    scale_x_continuous,
    scale_y_continuous,
    scale_y_discrete,
)
import numpy as np
import pandas as pd

from .hierarchy import label
from .theme import BLUE, GREY, INK, ORANGE, SLATE, canvas, columns, site_theme

WINDOW = 92  # days from 1 November to 31 January


def onsets(table: pd.DataFrame):  # noqa: ANN201
    """The onset of every season of each region as one row of hollow points, with the mean and the seasons without one.

    Regions are ordered by the mean onset of their confirmed seasons, the earliest at the bottom. A season without an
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
        + scale_x_continuous(limits=[0, WINDOW + 30.0], breaks=[0, 30, 60, 92], labels=["0", "30", "60", "92"])
        + labs(x="Days from 1 November to the onset", y="")
        + site_theme()
        + canvas(440, 300)
    )


def relation(points: pd.DataFrame, line: pd.DataFrame):  # noqa: ANN201
    """The onset of each season against the dipole index, one panel for each region, with the fitted median onset.

    Args:
        points: Rows with ``region``, ``dmi``, ``onset`` (days; the window end for a censored season) and ``event``.
        line: Rows with ``region``, ``dmi`` and ``median`` of the fitted median onset in days.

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
    return (
        plot
        + geom_line(aes("dmi", "median"), data=line, color=BLUE, size=1.3)
        + facet_wrap("region", ncol=columns(3, 2))
        + scale_y_continuous(limits=[0, WINDOW + 4.0], breaks=[0, 30, 60, 92])
        + labs(x="Dipole index", y="Onset (days from 1 November)")
        + site_theme()
        + canvas(660, 380, 6, 3, 2)
    )
