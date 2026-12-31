"""Concept diagrams of the first post of the series: what the pilot model says and what the sampler does.

Each function draws one idea in the manner of :mod:`application.diagrams.concepts`, on the same 66 millimetre square
panel, so
that two diagrams sit side by side on a page and stack on a phone: the generative story of a pilot (a prior on the rate,
an exposure, a count of failures) and the way a sampler turns its steps into a posterior (a trace, the discarded tuning
steps and the density of the draws that are kept). Colour follows the roles of the site: blue for the subject, slate for
the rest and orange for the one thing to notice. Every function returns a closed matplotlib figure and reads no data.
"""

from __future__ import annotations

from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from application.diagrams.concepts import (
    HAIRLINE,
    MEDIUM,
    NOTE,
    ORANGE_TEXT,
    PALE_BLUE,
    PANEL,
    STROKE,
    WALL,
    _arrow,
    _badge,
    _card,
    _panel,
    _text,
    tint,
)
from bayes.plot.theme import BLUE, INK, ORANGE, SLATE


def _stage(ax: plt.Axes, bottom: float, icon: str, title: str, note: str, colour: str, face: str, width: float) -> None:
    """One card of the story: a round icon badge, a title and a note, drawn at the left of the panel."""
    left, height = 4.0, 15.0
    _card(ax, left, bottom, width, height, face=face, edge=tint(colour, 0.55) if face != WALL else HAIRLINE)
    _badge(ax, (left + 6.0, bottom + height / 2), icon, colour, radius=3.6, size=9.0)
    _text(ax, (left + 11.5, bottom + height / 2 + 2.6), title, INK, NOTE - 0.4, MEDIUM, ha="left", va="center")
    _text(ax, (left + 11.5, bottom + height / 2 - 2.8), note, SLATE, NOTE - 1.8, ha="left", va="center")


def generative_story(prior: str = "Gamma(4, 40)", exposure: str = "2.85", observed: int = 1) -> plt.Figure:
    """How the data of the pilot arise from the failure rate: the model that the likelihood describes.

    The prior gives a failure rate, the rate and the exposure give the mean count of failures, and the pilot shows one
    count. Each card carries a small picture of its distribution, and the observed count is marked in orange.

    Args:
        prior: The prior of the failure rate, as text.
        exposure: The machine-years of the pilot, as text.
        observed: The number of failures that the pilot showed.

    Returns:
        The figure.
    """
    fig, ax = _panel()
    width = PANEL - 8.0
    # 1. the prior, with the picture of a Gamma density
    _stage(ax, 48.0, "lightbulb", "Prior belief", prior, SLATE, WALL, width)
    x = np.linspace(0.0, 1.0, 60)
    density = stats.gamma.pdf(x * 0.45, 4.0, scale=1 / 40.0)
    ax.fill_between(
        44.0 + x * 15.0, 50.0, 50.0 + density / density.max() * 10.5, color=tint(SLATE, 0.75), linewidth=0, zorder=3
    )
    ax.plot(44.0 + x * 15.0, 50.0 + density / density.max() * 10.5, color=SLATE, linewidth=STROKE * 0.9, zorder=4)
    # 2. the failure rate, a single draw from the prior
    _arrow(ax, (PANEL / 2, 47.4), (PANEL / 2, 42.6))
    _text(ax, (PANEL / 2 + 2.0, 45.0), "draw", SLATE, NOTE - 1.8, ha="left", va="center")
    _stage(ax, 27.0, "speedometer2", r"Failure rate $\theta$", "per machine-year", BLUE, PALE_BLUE, width)
    ax.plot([44.0, 59.0], [31.0, 31.0], color=SLATE, linewidth=STROKE * 0.7, zorder=3)
    ax.scatter([48.5], [31.0], s=22, color=BLUE, zorder=5, linewidth=0)
    ax.plot([48.5, 48.5], [31.0, 36.0], color=BLUE, linewidth=STROKE * 0.7, linestyle=(0, (2, 1.6)), zorder=4)
    # 3. the count of failures, a Poisson distribution, and the exposure that scales it
    _arrow(ax, (20.0, 26.4), (20.0, 21.6))
    _text(ax, (22.0, 24.0), "count", SLATE, NOTE - 1.8, ha="left", va="center")
    _stage(ax, 6.0, "hash", "Failures", r"$\mathrm{Poisson}(\theta T)$", SLATE, WALL, 40.0)
    counts = np.arange(5)
    heights = stats.poisson.pmf(counts, 0.9)
    for count, height in zip(counts, heights, strict=True):
        colour = ORANGE if count == observed else tint(SLATE, 0.4)
        ax.add_patch(
            Rectangle(
                (30.2 + count * 2.6, 8.0),
                2.0,
                height / heights.max() * 9.0,
                facecolor=colour,
                edgecolor="none",
                zorder=4,
            )
        )
    _card(ax, 48.0, 6.0, 14.0, 15.0, face=WALL)
    _badge(ax, (52.6, 15.6), "clock", SLATE, radius=2.6, size=6.5)
    _text(ax, (58.6, 15.6), r"$T$", INK, NOTE, MEDIUM, ha="center", va="center")
    _text(ax, (55.0, 10.0), exposure, SLATE, NOTE - 1.4, ha="center", va="center")
    _arrow(ax, (47.6, 13.5), (44.4, 13.5))
    _text(ax, (PANEL / 2, 2.4), f"Observed: d = {observed}", ORANGE_TEXT, NOTE - 1.2, MEDIUM, ha="center", va="center")
    return plt.close(fig) or fig


def sampler_walk(shape: float = 5.0, rate: float = 43.0, steps: int = 60, tune: int = 14, seed: int = 3) -> plt.Figure:
    """How a sampler turns steps into a posterior: a trace with its discarded tuning steps and the density of the rest.

    The trace starts in the tail, moves to the bulk of the posterior during the tuning steps (slate, discarded) and then
    wanders around it (blue, kept). The curve at the right is the density of the kept draws, which is the posterior.

    Args:
        shape: Shape of the Gamma posterior that the kept draws follow.
        rate: Rate of the Gamma posterior.
        steps: Number of steps drawn.
        tune: Number of the first steps that are the tuning phase.
        seed: Seed of the illustrative wander, so that the diagram does not change between runs.

    Returns:
        The figure.
    """
    fig, ax = _panel()
    posterior = stats.gamma(shape, scale=1.0 / rate)
    top = float(posterior.ppf(0.995))
    left, right, base, ceiling = 8.0, 43.0, 14.0, 50.0

    def y_of(values: np.ndarray) -> np.ndarray:
        return base + np.asarray(values) / top * (ceiling - base)

    generator = np.random.default_rng(seed)
    kept = posterior.ppf(np.clip(generator.permutation((np.arange(steps - tune) + 0.5) / (steps - tune)), 0.02, 0.98))
    walk = np.empty(steps)
    walk[:tune] = posterior.mean() + (0.8 * top - posterior.mean()) * np.exp(-np.arange(tune) / 3.0)
    smooth = 0.55 * kept + 0.45 * np.roll(kept, 1)
    walk[tune:] = np.clip(smooth, 0.02 * top, 0.98 * top)
    xs = left + np.arange(steps) / (steps - 1) * (right - left)
    cut = left + (tune - 0.5) / (steps - 1) * (right - left)
    ax.add_patch(
        Rectangle(
            (left, base - 1.0),
            cut - left,
            ceiling - base + 6.0,
            facecolor=tint(SLATE, 0.88),
            edgecolor="none",
            zorder=1,
        )
    )
    ax.plot([left, right + 1.0], [base - 1.0, base - 1.0], color=SLATE, linewidth=STROKE * 0.7, zorder=2)
    ax.plot([left, left], [base - 1.0, ceiling + 5.0], color=SLATE, linewidth=STROKE * 0.7, zorder=2)
    ax.plot(
        xs[: tune + 1], y_of(walk[: tune + 1]), color=SLATE, linewidth=STROKE * 1.1, zorder=4, solid_joinstyle="round"
    )
    ax.plot(xs[tune:], y_of(walk[tune:]), color=BLUE, linewidth=STROKE * 1.1, zorder=4, solid_joinstyle="round")
    ax.scatter(xs[:1], y_of(walk[:1]), s=26, facecolor="white", edgecolor=SLATE, linewidth=1.0, zorder=5)
    grid = np.linspace(0.0, top, 120)
    pdf = posterior.pdf(grid)
    wide = 16.0
    ax.fill_betweenx(
        y_of(grid), right + 3.0, right + 3.0 + pdf / pdf.max() * wide, color=tint(BLUE, 0.78), linewidth=0, zorder=2
    )
    ax.plot(right + 3.0 + pdf / pdf.max() * wide, y_of(grid), color=BLUE, linewidth=STROKE * 1.3, zorder=3)
    ax.plot([right + 3.0, right + 3.0], [base - 1.0, ceiling + 5.0], color=SLATE, linewidth=STROKE * 0.5, zorder=2)
    _arrow(
        ax,
        (right + 0.6, y_of(np.array([posterior.mean()]))[0]),
        (right + 2.6, y_of(np.array([posterior.mean()]))[0]),
        BLUE,
    )
    _text(ax, (left + 1.0, ceiling + 8.0), "Tuning", SLATE, NOTE - 1.0, MEDIUM, ha="left", va="center")
    _text(
        ax, ((cut + right) / 2 + 1.0, ceiling + 8.0), "Kept draws", BLUE, NOTE - 1.0, MEDIUM, ha="center", va="center"
    )
    _text(ax, (right + 11.0, ceiling + 8.0), "Posterior", INK, NOTE - 1.0, MEDIUM, ha="center", va="center")
    _text(ax, ((left + right) / 2, 8.2), "Iteration", SLATE, NOTE - 1.6, ha="center", va="center")
    _text(
        ax,
        (PANEL / 2, 2.8),
        "Discarded steps find the bulk;\nthe draws that follow trace the density",
        SLATE,
        NOTE - 1.8,
        ha="center",
        va="center",
        linespacing=1.3,
    )
    _ = ORANGE  # orange stays for the one thing to notice, which this diagram does not have
    return plt.close(fig) or fig
