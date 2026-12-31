"""Concept diagrams of the Beta regression post: from raw signals to diagnostics, and the structure of the model.

Both are drawn in the manner of :mod:`application.diagrams.concepts`, in millimetres, with the colours of the site. The
signals
are sketches, not measurements: they show what each diagnostic measures on a typical cycle. Every function returns a
closed matplotlib figure and reads no data.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from application.diagrams.concepts import (
    HAIRLINE,
    MEDIUM,
    NOTE,
    PALE_BLUE,
    PANEL,
    STROKE,
    WALL,
    WIDTH,
    _arrow,
    _badge,
    _canvas,
    _card,
    _panel,
    _text,
    tint,
)
from bayes.plot.theme import BLUE, INK, ORANGE, SLATE


def _signal(kind: str) -> tuple[np.ndarray, np.ndarray]:
    """A typical signal of one cycle on the unit square: ``current`` is a constant-current phase then a taper."""
    x = np.linspace(0.0, 1.0, 160)
    if kind == "current":
        y = np.where(x < 0.42, 1.0, 0.16 + 0.84 * np.exp(-(x - 0.42) * 6.5))
    else:  # discharge voltage: a quick drop, a long plateau and the knee at the end of discharge
        y = 0.74 + 0.26 * np.exp(-x * 22.0) - 0.30 * x - 0.55 * np.clip((x - 0.82) / 0.18, 0.0, 1.0) ** 2
    return x, np.clip(y, 0.02, 1.0)


def _plot(ax: plt.Axes, box: tuple[float, float, float, float], kind: str) -> None:
    """One signal in a box of ``(left, bottom, width, height)`` millimetres, with its axes, area and summaries."""
    left, bottom, width, height = box
    x, y = _signal(kind)
    xs, ys = left + x * width, bottom + y * height
    ax.plot([left, left], [bottom - 0.5, bottom + height + 1.5], color=SLATE, linewidth=STROKE * 0.6, zorder=3)
    ax.plot([left - 0.5, left + width + 1.5], [bottom, bottom], color=SLATE, linewidth=STROKE * 0.6, zorder=3)
    ax.fill_between(xs, bottom, ys, color=tint(BLUE, 0.8), linewidth=0, zorder=2)
    ax.plot(xs, ys, color=BLUE, linewidth=STROKE * 1.5, zorder=5, solid_capstyle="round", solid_joinstyle="round")
    if kind == "current":
        level = bottom + float(y.mean()) * height
        ax.plot(
            [left, left + width], [level, level], color=SLATE, linewidth=STROKE * 0.8, linestyle=(0, (3, 2)), zorder=4
        )
        _text(ax, (left + width + 1.5, level), "mean", SLATE, NOTE - 2.0, ha="left", va="center")
    else:
        peak, rms = bottom + float(y.max()) * height, bottom + float(np.sqrt((y**2).mean())) * height
        ax.plot(
            [left, left + width], [peak, peak], color=SLATE, linewidth=STROKE * 0.8, linestyle=(0, (1, 2)), zorder=4
        )
        ax.plot([left, left + width], [rms, rms], color=SLATE, linewidth=STROKE * 0.8, linestyle=(0, (3, 2)), zorder=4)
        ax.scatter([xs[int(np.argmax(y))]], [peak], s=14, color=BLUE, zorder=6, linewidth=0)
        _text(ax, (left + width + 1.5, peak), "peak", SLATE, NOTE - 2.0, ha="left", va="center")
        _text(ax, (left + width + 1.5, rms), "rms", SLATE, NOTE - 2.0, ha="left", va="center")


def signals_to_features() -> plt.Figure:
    """What the four diagnostics measure: two summaries of the charging current and two of the discharge voltage.

    Each signal is sketched with its axes and the quantity that is summarised: the shaded area under it, the mean of
    the current, and the peak and the root-mean-square level of the voltage, whose ratio is the crest factor. Lines
    join each sketch to the two diagnostics that come from it.

    Returns:
        The figure: the two signals of a cycle at the left and the four diagnostics at the right.
    """
    fig, ax = _canvas(84.0)
    _text(ax, (3.0, 82.0), "Raw signals of one cycle", SLATE, NOTE - 1.2, MEDIUM, ha="left", va="center")
    _text(ax, (72.0, 82.0), "Four diagnostics of the cycle", SLATE, NOTE - 1.2, MEDIUM, ha="left", va="center")
    cards = (
        (
            48.0,
            "lightning-charge",
            "Charging current",
            "current",
            ((64.0, "Area under the current"), (52.0, "Mean of the current")),
        ),
        (
            14.0,
            "battery-half",
            "Discharge voltage",
            "voltage",
            ((34.0, "Area under the voltage"), (22.0, "Crest factor (peak ÷ rms)")),
        ),
    )
    for bottom, icon, title, kind, chips in cards:
        _card(ax, 3.0, bottom, 56.0, 31.0)
        _badge(ax, (9.5, bottom + 25.0), icon, SLATE, radius=3.2, size=8.0)
        _text(ax, (14.5, bottom + 25.0), title, INK, NOTE - 0.4, MEDIUM, ha="left", va="center")
        _plot(ax, (9.0, bottom + 4.5, 36.0, 15.5), kind)
        for chip_bottom, text in chips:
            middle = chip_bottom + 4.5
            ax.plot(
                [59.5, 66.0, 69.0],
                [bottom + 15.5, bottom + 15.5, middle],
                color=tint(SLATE, 0.35),
                linewidth=STROKE * 0.7,
                zorder=2,
            )
            _card(ax, 69.0, chip_bottom, 48.0, 9.0, face=PALE_BLUE, edge=tint(BLUE, 0.55))
            ax.scatter([73.2], [middle], s=18, color=BLUE, linewidth=0, zorder=5)
            _text(ax, (76.5, middle), text, INK, NOTE - 1.4, ha="left", va="center")
    _text(
        ax,
        (WIDTH / 2, 6.0),
        "Sketches of a typical cycle, not measurements",
        SLATE,
        NOTE - 2.2,
        ha="center",
        va="center",
    )
    return plt.close(fig) or fig


def model_structure() -> plt.Figure:
    """The Beta regression from its inputs to the observed state of health, in four steps with a sketch of each.

    The blue cards hold the parts that are learned from the data (the curve and its effects, and the precision of the
    Beta); the sketches show the standardised diagnostics, the decaying curve, the inverse logit that keeps the mean in
    (0, 1), and the Beta density around the mean, with an observed value in orange.

    Returns:
        The figure.
    """
    fig, ax = _panel()
    height, step, first = 13.0, 15.6, 51.0
    steps = (
        ("sliders", "Inputs", r"cycle $k$, diagnostics $x$", False),
        ("graph-down", "Linear predictor", r"$\eta = \alpha - A(1-e^{-\lambda k}) + x^{\top}\beta$", True),
        ("arrow-down-up", "Mean on (0, 1)", r"$\mu = \mathrm{logit}^{-1}(\eta)$", False),
        ("bullseye", "Observation", r"$y \sim \mathrm{Beta}(\mu\phi,\,(1-\mu)\phi)$", True),
    )
    box_left, box_width = 47.0, 13.0
    for index, (icon, title, note, learned) in enumerate(steps):
        bottom = first - index * step
        colour = BLUE if learned else SLATE
        _card(
            ax,
            3.0,
            bottom,
            PANEL - 6.0,
            height,
            face=PALE_BLUE if learned else WALL,
            edge=tint(BLUE, 0.55) if learned else HAIRLINE,
        )
        _badge(ax, (8.6, bottom + height / 2), icon, colour, radius=3.0, size=7.5)
        _text(ax, (13.6, bottom + height / 2 + 2.6), title, INK, NOTE - 1.0, MEDIUM, ha="left", va="center")
        _text(ax, (13.6, bottom + height / 2 - 2.6), note, SLATE, NOTE - 2.2, ha="left", va="center")
        base, top = bottom + 2.2, bottom + height - 2.2
        x = np.linspace(0.0, 1.0, 80)
        xs = box_left + x * box_width
        ax.plot([box_left, box_left + box_width], [base, base], color=SLATE, linewidth=STROKE * 0.5, zorder=3)
        if index == 0:
            for position, size in enumerate((0.55, 0.9, 0.35, 0.7)):
                ax.add_patch(
                    plt.Rectangle(
                        (box_left + 1.0 + position * 3.1, base),
                        2.0,
                        size * (top - base),
                        facecolor=tint(SLATE, 0.45),
                        edgecolor="none",
                        zorder=4,
                    )
                )
        elif index == 1:
            ys = base + (top - base) * (0.25 + 0.75 * np.exp(-2.6 * x))
            ax.plot(xs, ys, color=BLUE, linewidth=STROKE * 1.4, zorder=4, solid_capstyle="round")
        elif index == 2:
            ys = base + (top - base) * (1.0 / (1.0 + np.exp(-(x - 0.5) * 10.0)))
            ax.plot(
                [box_left, box_left + box_width],
                [top, top],
                color=SLATE,
                linewidth=STROKE * 0.5,
                linestyle=(0, (1, 2)),
                zorder=3,
            )
            ax.plot(xs, ys, color=SLATE, linewidth=STROKE * 1.4, zorder=4, solid_capstyle="round")
        else:
            density = stats.beta.pdf(np.clip(x, 0.02, 0.98), 7.0, 2.2)
            ys = base + (top - base) * density / density.max()
            ax.fill_between(xs, base, ys, color=tint(BLUE, 0.78), linewidth=0, zorder=3)
            ax.plot(xs, ys, color=BLUE, linewidth=STROKE * 1.4, zorder=4, solid_capstyle="round")
            ax.scatter(
                [box_left + 0.78 * box_width],
                [base],
                s=16,
                facecolor="white",
                edgecolor=ORANGE,
                linewidth=1.2,
                zorder=6,
            )
        if index < len(steps) - 1:
            _arrow(ax, (PANEL / 2, bottom - 0.3), (PANEL / 2, bottom - 2.6))
    _text(ax, (PANEL / 2, 1.8), "Blue: parts learned from the data", BLUE, NOTE - 2.4, ha="center", va="center")
    return plt.close(fig) or fig
