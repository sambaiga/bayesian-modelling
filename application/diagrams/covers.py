"""Card images of the agriculture and battery posts, drawn from the numbers of the posts and not from a template.

A card is 1200 by 630 pixels, the size of the images of the other posts. Each card shows the result of its post on
one set of axes: the planting day that the dipole moves (Part 2) and the plans of the record and of the model in two
seasons (Part 3); the battery card shows which lives a test that stops early has seen. Colour follows the roles of the
site: blue for the model, slate for the record, orange for the onset, and the chemistries of the battery posts in their
own blue and orange.
Every function returns a closed matplotlib figure and reads nothing from a file.
"""

from __future__ import annotations

from typing import Any

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from application.diagrams.concepts import HAIRLINE, MEDIUM, ORANGE_TEXT, TEXT, WALL, tint
from bayes.plot.theme import BLUE, INK, ORANGE, SLATE

mpl.rcParams.update({"svg.fonttype": "path"})

WIDTH, HEIGHT = 1200, 630
WINDOW = 92
MONTHS = ((1, "1 Nov"), (31, "1 Dec"), (62, "1 Jan"), (92, "31 Jan"))
SIZE = 12.5  # points at 100 dpi, about 17 pixels


def _canvas() -> tuple[plt.Figure, plt.Axes]:
    """A 1200 by 630 pixel figure whose data coordinates are pixels, origin at the bottom left."""
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=WALL)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    return fig, ax


def _write(
    ax: plt.Axes, x: float, y: float, text: str, colour: str = INK, font: FontProperties = TEXT, **kw: Any
) -> None:
    kw.setdefault("fontsize", SIZE)
    ax.text(x, y, text, fontproperties=font, color=colour, **kw)


def _day_axis(ax: plt.Axes, left: float, right: float, y: float, label: str = "Planting day") -> None:
    """The horizontal axis of the 92 days of the window, ticked at the first of each month."""
    ax.plot([left, right], [y, y], color=SLATE, lw=1.2, solid_capstyle="butt")
    for day, name in MONTHS:
        x = left + (day - 1) / (WINDOW - 1) * (right - left)
        ax.plot([x, x], [y, y - 7], color=SLATE, lw=1.2)
        _write(ax, x, y - 26, name, colour=SLATE, ha="center", va="center")
    _write(ax, (left + right) / 2, y - 58, label, colour=INK, ha="center", va="center", font=MEDIUM)


def plant_days(
    days: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    record_day: float,
    onset_day: float,
    season: int,
    low: float = 20.0,
    high: float = 40.0,
) -> plt.Figure:
    """Expected loss of each planting day after a positive and after a negative dipole, with the record's day.

    Args:
        days: Planting days, counted from 1 November.
        positive: Expected loss in days of delay after a positive dipole, one value for each day.
        negative: Expected loss after a negative dipole.
        record_day: The planting day of least loss under the record alone.
        onset_day: The onset of the season that the post opens with.
        season: The year of that season.
        low: Bottom of the loss axis.
        high: Top of the loss axis; a curve above it is clipped.

    Returns:
        The figure.

    Raises:
        ValueError: If the curves do not have one value for each day.
    """
    days = np.asarray(days, dtype=float)
    if len(positive) != days.size or len(negative) != days.size:
        raise ValueError("each curve needs one value for each day")
    left, right, bottom, top = 110.0, 1120.0, 140.0, 540.0

    def px(day: float) -> float:
        return left + (day - 1) / (WINDOW - 1) * (right - left)

    def py(loss: float) -> float:
        return bottom + (min(loss, high) - low) / (high - low) * (top - bottom)

    fig, ax = _canvas()
    for value in (25.0, 30.0, 35.0):
        ax.plot([left, right], [py(value)] * 2, color=HAIRLINE, lw=0.8, zorder=1)
        _write(ax, left - 14, py(value), f"{value:.0f}", colour=SLATE, ha="right", va="center")
    _write(ax, left - 14, top + 38, "Expected loss, days of delay", colour=SLATE, ha="left", va="center")
    _day_axis(ax, left, right, bottom - 18)
    ax.plot([px(record_day)] * 2, [bottom - 18, py(36.0)], color=SLATE, lw=1.4, ls=(0, (2, 3)), zorder=2)
    _write(
        ax, px(record_day), py(36.0) + 18, f"Record alone: day {record_day:.0f}", colour=SLATE, ha="center", va="center"
    )
    ax.plot([px(onset_day)] * 2, [bottom - 18, bottom + 42], color=ORANGE, lw=3.0, zorder=3)
    late = px(onset_day) > right - 200  # near the end of the window the label sits to the left of the line
    _write(
        ax,
        px(onset_day) + (-12 if late else 12),
        bottom + 30,
        f"Onset in {season}: day {onset_day:.0f}",
        colour=ORANGE_TEXT,
        ha="right" if late else "left",
        va="center",
    )
    for values, colour, width, label in (
        (positive, SLATE, 2.4, "Positive dipole"),
        (negative, BLUE, 4.2, "Negative dipole"),
    ):
        ax.plot(
            [px(float(day)) for day in days],
            [py(float(value)) for value in values],
            color=colour,
            lw=width,
            solid_capstyle="round",
            zorder=4,
        )
        best = int(np.argmin(values))
        ax.plot(px(float(days[best])), py(float(values[best])), "o", ms=13, mfc="white", mec=colour, mew=2.6, zorder=6)
        above = colour == BLUE
        _write(
            ax,
            px(float(days[best])),
            py(float(values[best])) + (34 if above else -34),
            f"Day {days[best]:.0f}",
            colour=BLUE if above else INK,
            ha="center",
            va="center",
            font=MEDIUM,
        )
        _write(  # each curve is named where the plot has room: the blue one at its left, the slate one at its rise
            ax,
            px(2) if above else px(84),
            py(float(values[1])) + 30 if above else py(35.6),
            label,
            colour=BLUE if above else INK,
            ha="left" if above else "right",
            va="center",
            font=MEDIUM,
        )
    left_x = px(float(days[int(np.argmin(positive))]))
    right_x = px(float(days[int(np.argmin(negative))]))
    y = top - 8
    ax.plot([left_x, left_x, right_x, right_x], [y - 8, y, y, y - 8], color=INK, lw=1.4, zorder=3)
    gap = days[int(np.argmin(negative))] - days[int(np.argmin(positive))]
    _write(
        ax, (left_x + right_x) / 2, y + 22, f"{gap:.0f} days later", colour=INK, ha="center", va="center", font=MEDIUM
    )
    return fig


def two_seasons(rows: list[dict[str, Any]]) -> plt.Figure:
    """The planting day of the record and of the model against the onset, in each of several seasons.

    Args:
        rows: One dictionary for each season with ``season``, ``index`` (the dipole index), ``onset``,
            ``record_day``, ``record_loss``, ``model_day`` and ``model_loss``, all days counted from 1 November.

    Returns:
        The figure, one band for each season on the shared axis of the 92 days.

    Raises:
        ValueError: If there are no rows or more than three.
    """
    if not 1 <= len(rows) <= 3:
        raise ValueError("a card shows one to three seasons")
    left, right, bottom = 250.0, 1120.0, 110.0

    def px(day: float) -> float:
        return left + (day - 1) / (WINDOW - 1) * (right - left)

    fig, ax = _canvas()
    _day_axis(ax, left, right, bottom, label="Day of the window")
    height = 104.0
    spacing = 200.0
    first = HEIGHT - 170.0 + (2 - len(rows)) * spacing / 2
    for number, row in enumerate(rows):
        centre = first - number * spacing
        low, high = centre - height / 2, centre + height / 2
        ax.fill_between([px(1), px(row["onset"])], low, high, color=tint(ORANGE, 0.86), lw=0, zorder=1)
        ax.fill_between([px(row["onset"]), px(WINDOW)], low, high, color=tint(SLATE, 0.92), lw=0, zorder=1)
        ax.plot([px(row["onset"])] * 2, [low - 6, high + 6], color=ORANGE, lw=3.4, zorder=3)
        _write(ax, px(1) + 12, centre, "False start", colour=ORANGE_TEXT, ha="left", va="center")
        if px(WINDOW) - px(row["onset"]) > 90:  # the label needs room beyond the onset line
            _write(ax, px(WINDOW) - 12, centre, "Delay", colour=SLATE, ha="right", va="center")
        ax.plot(px(row["record_day"]), centre, "s", ms=15, mfc="white", mec=SLATE, mew=2.6, zorder=5)
        ax.plot(px(row["model_day"]), centre, "o", ms=17, mfc=BLUE, mec="white", mew=1.8, zorder=6)
        _write(ax, 48, centre + 16, f"{row['season']}", colour=INK, font=MEDIUM, fontsize=22, ha="left", va="center")
        _write(
            ax,
            48,
            centre - 16,
            f"Dipole index {row['index']:.2f}".replace("-", "−"),
            colour=SLATE,
            ha="left",
            va="center",
        )
        _write(
            ax,
            px(row["record_day"]) - 10,
            high + 20,
            f"Record: day {row['record_day']:.0f}, loss {row['record_loss']:.0f}",
            colour=SLATE,
            ha="right",
            va="center",
            font=MEDIUM,
        )
        _write(
            ax,
            px(row["onset"]) + (-12 if px(row["onset"]) > right - 170 else 12),
            high + 20,
            f"Onset: day {row['onset']:.0f}",
            colour=ORANGE_TEXT,
            ha="right" if px(row["onset"]) > right - 170 else "left",
            va="center",
            font=MEDIUM,
        )
        before = row["model_day"] < row["onset"]  # the label stays on its own side of the onset line
        _write(
            ax,
            px(row["model_day"]) + (6 if before else -2),
            low - 22,
            f"Model: day {row['model_day']:.0f}, loss {row['model_loss']:.0f}",
            colour=BLUE,
            ha="right" if before else "left",
            va="center",
            font=MEDIUM,
        )
    return fig


def early_stop(lives: pd.DataFrame, stop: float, colours: dict[str, str] | None = None) -> plt.Figure:
    """The end of life of each cell, with the ones that a test stopping at a cycle has seen and the ones still running.

    Each cell is a row, grouped by chemistry. A filled point is an end of life that the test saw. A cell that was still
    running at the stop is held at the stop by a ring, and a dotted line runs on to the end of life that the test did
    not see.

    Args:
        lives: Rows with ``cell``, ``chemistry`` and ``eol``, the cycle at which the cell first crossed the limit.
        stop: The cycle at which the test stops.
        colours: Colour of each chemistry in the order of the groups; blue then orange by default.

    Returns:
        The figure.

    Raises:
        ValueError: If there are no cells, or if no end of life lies on either side of the stop.
    """
    if lives.empty:
        raise ValueError("the card needs at least one cell")
    if not ((lives["eol"] <= stop).any() and (lives["eol"] > stop).any()):
        raise ValueError("the stop must separate lives that are seen from lives that are not")
    groups = list(dict.fromkeys(lives["chemistry"]))
    palette = colours or dict(zip(groups, (BLUE, ORANGE, SLATE), strict=False))
    low, high = 450.0, float(max(1500.0, np.ceil(lives["eol"].max() / 100) * 100))
    left, right, axis = 210.0, 1130.0, 150.0

    def px(cycle: float) -> float:
        return left + (cycle - low) / (high - low) * (right - left)

    fig, ax = _canvas()
    top, step, gap = 540.0, 25.0, 16.0
    row = top
    seen = int((lives["eol"] <= stop).sum())
    running = len(lives) - seen
    for number, name in enumerate(groups):
        cells = lives[lives["chemistry"] == name].sort_values("eol")
        first = row
        for record in cells.itertuples():
            ended = float(record.eol)
            colour = palette[name]
            if ended <= stop:
                ax.plot([px(low), px(ended)], [row, row], color=tint(colour, 0.55), lw=1.6, zorder=2)
                ax.plot(px(ended), row, "o", ms=11, mfc=colour, mec="white", mew=1.4, zorder=5)
            else:
                ax.plot([px(low), px(stop)], [row, row], color=tint(colour, 0.55), lw=1.6, zorder=2)
                ax.plot([px(stop), px(ended)], [row, row], color=SLATE, lw=1.6, ls=(0, (1, 3)), zorder=2)
                ax.plot(px(ended), row, "o", ms=9, mfc="white", mec=SLATE, mew=1.5, zorder=4)
                ax.plot(px(stop), row, "o", ms=11, mfc="white", mec=INK, mew=2.0, zorder=6)
            row -= step
        label_colour = ORANGE_TEXT if palette[name] == ORANGE else palette[name]
        _write(
            ax,
            left - 22,
            (first + row + step) / 2,
            name,
            colour=label_colour,
            font=MEDIUM,
            fontsize=16,
            ha="right",
            va="center",
        )
        if number < len(groups) - 1:
            row -= gap
    bottom = row + step
    ax.plot([px(stop)] * 2, [axis + 20, top + 28], color=SLATE, lw=1.6, ls=(0, (4, 3)), zorder=3)
    _write(
        ax,
        px(stop),
        top + 46,
        f"Test stops at {stop:.0f} cycles",
        colour=SLATE,
        font=MEDIUM,
        fontsize=14,
        ha="center",
        va="center",
    )
    ax.plot([px(low), px(high)], [axis, axis], color=SLATE, lw=1.2, solid_capstyle="butt")
    for tick in range(500, int(high) + 1, 200):
        ax.plot([px(tick)] * 2, [axis, axis - 7], color=SLATE, lw=1.2)
        _write(ax, px(tick), axis - 26, f"{tick:,}", colour=SLATE, ha="center", va="center")
    _write(
        ax,
        (left + right) / 2,
        axis - 62,
        "Cycle of the first crossing of the end-of-life limit",
        colour=INK,
        font=MEDIUM,
        ha="center",
        va="center",
    )
    key_x, key_y = px(stop) + 150, top - 12
    ax.plot(key_x, key_y, "o", ms=11, mfc=BLUE, mec="white", mew=1.4, zorder=5)
    _write(ax, key_x + 22, key_y, f"{seen} lives seen", colour=INK, font=MEDIUM, fontsize=15, va="center")
    ax.plot(key_x, key_y - 44, "o", ms=11, mfc="white", mec=INK, mew=2.0, zorder=5)
    _write(
        ax, key_x + 22, key_y - 44, f"{running} cells still running", colour=INK, font=MEDIUM, fontsize=15, va="center"
    )
    _write(ax, key_x + 22, key_y - 68, "the longest lives of the batch", colour=SLATE, va="center")
    del bottom
    return fig
