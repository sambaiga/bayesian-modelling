"""Card images of the agriculture series, drawn from the numbers of the posts and not from a template.

A card is 1200 by 630 pixels, the size of the images of the other posts. Each card shows the result of its post on
one set of axes: the planting day that the dipole moves (Part 2) and the plans of the record and of the model in two
seasons (Part 3). Colour follows the roles of the site: blue for the model, slate for the record, orange for the onset.
Every function returns a closed matplotlib figure and reads nothing from a file.
"""

from __future__ import annotations

from typing import Any

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import numpy as np

from .concepts import HAIRLINE, MEDIUM, ORANGE_TEXT, TEXT, WALL, tint
from .theme import BLUE, INK, ORANGE, SLATE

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
