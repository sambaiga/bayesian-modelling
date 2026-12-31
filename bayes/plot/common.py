"""Helpers shared by the figures: a tint of a colour, direct labels with a halo and the placement of labels."""

from __future__ import annotations

from lets_plot import aes, geom_text
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from bayes.plot.theme import INK, SITE_FONT


def tint(colour: str, amount: float = 0.85) -> str:
    """Mix a colour with white, for bands and fills.

    Args:
        colour: Colour as ``#RRGGBB``.
        amount: Share of white, from 0 (the colour) to 1 (white).

    Returns:
        The mixed colour as ``#RRGGBB``.
    """
    rgb = np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)])
    return "#" + "".join(f"{int(value):02X}" for value in rgb + (255 - rgb) * amount)


def label(frame: pd.DataFrame, colour: str = INK, hjust: float = 0.0, size: float = 5.2):
    """Direct labels with a white halo, from a frame with columns ``x``, ``y`` and ``label``.

    Args:
        frame: Positions and texts of the labels, with the facet columns when the figure has facets.
        colour: Colour of the text.
        hjust: Horizontal justification, 0 for left and 1 for right.
        size: Text size.

    Returns:
        A Lets-Plot text layer.
    """
    return geom_text(
        aes("x", "y", label="label"),
        data=frame,
        color=colour,
        hjust=hjust,
        size=size,
        family=SITE_FONT,
        halo_width=2,
        halo_color="white",
        inherit_aes=False,
    )


def peak(values: np.ndarray) -> tuple[float, float]:
    """Position and height of the mode of the kernel density of the values, where a direct label belongs.

    Args:
        values: The draws of one density.

    Returns:
        The value at the highest point of the density and that height.
    """
    grid = np.linspace(float(np.min(values)), float(np.max(values)), 400)
    density = gaussian_kde(values, bw_method="silverman")(grid)
    top = int(np.argmax(density))
    return float(grid[top]), float(density[top])


def spread(values: list[float], gap: float) -> list[float]:
    """Move values apart so that neighbours are at least ``gap`` apart, keeping their order, for labels at line ends.

    Args:
        values: Positions, in any order.
        gap: Smallest distance between two neighbours.

    Returns:
        The adjusted positions, in the order of the input.
    """
    order = np.argsort(values)
    placed: list[float] = []
    for index in order:
        position = values[index]
        placed.append(max(position, placed[-1] + gap) if placed else position)
    result = np.empty(len(values))
    result[order] = placed
    return result.tolist()
