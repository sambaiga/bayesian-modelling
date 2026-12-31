"""Concept diagrams of the series, drawn with matplotlib and Bootstrap Icons in the manner of the book's diagrams.

Each function draws one idea: the three levels of pooling of the cells of a fleet, and the decision of an operator who
must retire a cell or leave it in service. A diagram is authored at its final size, in millimetres, so that its type is
never rescaled: the canvas is 120 mm wide and the page shows it at most 560 pixels wide. Colour follows the roles
of the site: blue for the first chemistry and for the subject, orange for the second chemistry and for what to notice,
slate for the fleet, the links and the text. Text and icons are written as outlines, so the SVG needs no font.
Every function returns a closed matplotlib figure; none reads a model or a file.
"""

from __future__ import annotations

from typing import Any

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np

from bayes.plot.icons import ASSETS, icon, iconfont
from bayes.plot.theme import BLUE, INK, ORANGE, SLATE

ORANGE_TEXT = "#B3471B"  # orange darkened to read as text

mpl.rcParams.update({"svg.fonttype": "path", "mathtext.fontset": "cm"})

TEXT = FontProperties(fname=str(ASSETS / "LibreFranklin-Regular.ttf"))
MEDIUM = FontProperties(fname=str(ASSETS / "LibreFranklin-Medium.ttf"))
NOTE, LABEL = 9.0, 10.0  # points; the diagrams are 120 mm wide and shown smaller, so the type is a little large
WIDTH = 120.0
WALL, PALE_BLUE, HAIRLINE = "#F8FAFC", "#EAF3FA", "#CBD5E1"
WHITE = "#FFFFFF"
STROKE = 0.85


def tint(colour: str, amount: float) -> str:
    """Mix a colour with white; 0 keeps the colour and 1 gives white.

    Args:
        colour: Colour as ``#RRGGBB``.
        amount: Share of white.

    Returns:
        The mixed colour as ``#RRGGBB``.
    """
    rgb = np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)])
    return "#" + "".join(f"{int(value):02X}" for value in rgb + (255 - rgb) * amount)


def _canvas(height: float) -> tuple[plt.Figure, plt.Axes]:
    """A figure ``WIDTH`` by ``height`` millimetres whose data coordinates are millimetres."""
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def _text(
    ax: plt.Axes, xy: tuple[float, float], text: str, colour: str = INK, size: float = NOTE, font: Any = TEXT, **kw: Any
) -> None:
    ax.text(*xy, text, fontproperties=font, fontsize=size, color=colour, **kw)


def _glyph(ax: plt.Axes, xy: tuple[float, float], name: str, size: float, colour: str, zorder: int = 6) -> None:
    ax.text(*xy, icon(name), fontproperties=iconfont(size), color=colour, ha="center", va="center", zorder=zorder)


def _card(
    ax: plt.Axes, left: float, bottom: float, width: float, height: float, face: str = WALL, edge: str = HAIRLINE
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (left, bottom),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=1.4",
            facecolor=face,
            edgecolor=edge,
            linewidth=STROKE * 0.7,
            zorder=1,
        )
    )


def _line(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    colour: str = SLATE,
    width: float = 0.5,
    dashed: bool = False,
) -> None:
    ax.plot(
        [start[0], end[0]],
        [start[1], end[1]],
        color=colour,
        linewidth=STROKE * width,
        linestyle=(0, (3, 2)) if dashed else "solid",
        zorder=2,
        solid_capstyle="round",
    )


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], colour: str = SLATE) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=6,
            color=colour,
            linewidth=STROKE * 0.9,
            shrinkA=0,
            shrinkB=0,
            zorder=2,
        )
    )


def _badge(
    ax: plt.Axes,
    xy: tuple[float, float],
    name: str,
    colour: str,
    radius: float = 3.4,
    size: float = 8.5,
    ring: bool = False,
) -> None:
    """An icon in a round badge: filled in the colour, or a white badge with a ring."""
    ax.add_patch(
        Circle(xy, radius, facecolor=WHITE if ring else colour, edgecolor=colour, linewidth=STROKE * 1.2, zorder=5)
    )
    _glyph(ax, xy, name, size, colour if ring else WHITE)


SQUEEZE = 0.7  # the fan from the top card to the cells is drawn at this share of its first height, for a phone


def up(y: float) -> float:
    """A height above the row of cells (20 mm), compressed by ``SQUEEZE`` so that a panel is about as tall as wide."""
    return 20.0 + (y - 20.0) * SQUEEZE


TOP = up(62.0)  # the bottom of the top card
PANEL, PANEL_HEIGHT = 66.0, 66.0  # the three pooling panels are shown side by side and stacked on a phone
SPACING, GAP = 4.5, 4.0


def _layout(chemistry_of: dict[str, str], held_out: list[str]) -> list[dict[str, Any]]:
    """The 13 cells along the bottom: chemistry by chemistry, with a gap between them and the held-out cell last."""
    names = list(dict.fromkeys(chemistry_of.values()))
    cells: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        members = [cell for cell, chemistry in chemistry_of.items() if chemistry == name]
        members.sort(key=lambda cell: cell in held_out)
        cells.extend({"cell": cell, "chemistry": name, "held": cell in held_out, "group": index} for cell in members)
    total = len(cells) * SPACING + (len(names) - 1) * GAP
    start = (PANEL - total) / 2 + SPACING / 2
    for position, cell in enumerate(cells):
        cell["x"] = start + position * SPACING + cell["group"] * GAP
    return cells


def _batteries(ax: plt.Axes, cells: list[dict[str, Any]], colours: dict[str, str], y: float) -> None:
    """The cells as battery icons in the colour of their chemistry; a held-out cell has a dashed ring."""
    first_held = True
    for cell in cells:
        colour = colours[cell["chemistry"]]
        _glyph(ax, (cell["x"], y), "battery-half", 9.0, colour)
        if cell["held"]:
            ax.add_patch(
                Circle(
                    (cell["x"], y),
                    2.7,
                    facecolor="none",
                    edgecolor=colour,
                    linewidth=STROKE * 0.9,
                    linestyle=(0, (2, 1.6)),
                    zorder=4,
                )
            )
            if first_held:
                _text(ax, (cell["x"], y - 5.2), "Held out", SLATE, NOTE - 1.6, ha="center", va="center")
                first_held = False


def _note(ax: plt.Axes, text: str) -> None:
    """Two short lines under a panel."""
    _text(ax, (PANEL / 2, 4.0), text, SLATE, NOTE - 1.4, ha="center", va="center", linespacing=1.4)


def _panel(height: float = PANEL_HEIGHT) -> tuple[plt.Figure, plt.Axes]:
    """A pooling panel of ``PANEL`` by ``height`` millimetres in data coordinates of millimetres."""
    fig = plt.figure(figsize=(PANEL / 25.4, height / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, PANEL)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def complete(chemistry_of: dict[str, str], held_out: list[str], colours: dict[str, str]) -> plt.Figure:
    """Complete pooling: one curve for the whole fleet, so every cell, and any new cell, receives it.

    Args:
        chemistry_of: Chemistry of each cell, in the order to be drawn.
        held_out: Cells kept back for testing, drawn with a dashed ring.
        colours: Colour of each chemistry.

    Returns:
        The figure.
    """
    fig, ax = _panel()
    cells = _layout(chemistry_of, held_out)
    middle = PANEL / 2
    for cell in cells:
        _line(ax, (middle, TOP), (cell["x"], 20.0), width=0.45)
    _card(ax, middle - 20, TOP, 40.0, 13.0, face=PALE_BLUE, edge=tint(BLUE, 0.55))
    _glyph(ax, (middle - 14.5, TOP + 6.5), "boxes", 10.0, SLATE)
    _glyph(ax, (middle - 8.0, TOP + 6.5), "graph-down", 10.0, BLUE)
    _text(ax, (middle - 3.5, TOP + 6.5), "One curve", INK, NOTE - 1.0, MEDIUM, ha="left", va="center")
    _batteries(ax, cells, colours, 15.0)
    _note(ax, "The same curve for every cell,\nand for a new cell")
    return plt.close(fig) or fig


def none(chemistry_of: dict[str, str], held_out: list[str], colours: dict[str, str]) -> plt.Figure:
    """No pooling: every cell has a curve of its own, and a new cell has nothing but the prior.

    Args:
        chemistry_of: Chemistry of each cell, in the order to be drawn.
        held_out: Cells kept back for testing, drawn with a dashed ring.
        colours: Colour of each chemistry.

    Returns:
        The figure.
    """
    fig, ax = _panel()
    cells = _layout(chemistry_of, held_out)
    level, radius = up(55.0), 2.0
    for cell in cells:
        colour = colours[cell["chemistry"]]
        if cell["held"]:
            _badge(ax, (cell["x"], level), "question-lg", SLATE, radius=radius, size=6.0, ring=True)
            ax.add_patch(
                Circle(
                    (cell["x"], level),
                    radius,
                    facecolor="none",
                    edgecolor=SLATE,
                    linewidth=STROKE * 0.9,
                    linestyle=(0, (2, 1.6)),
                    zorder=6,
                )
            )
        else:
            _line(ax, (cell["x"], level - radius), (cell["x"], 20.0), width=0.45)
            _badge(ax, (cell["x"], level), "graph-down", colour, radius=radius, size=6.0)
    held = next(cell for cell in cells if cell["held"])
    _text(ax, (held["x"], level + 5.0), "No curve", SLATE, NOTE - 1.6, ha="center", va="center")
    _batteries(ax, cells, colours, 15.0)
    _note(ax, "A curve from each record;\na new cell has none")
    return plt.close(fig) or fig


def partial(chemistry_of: dict[str, str], held_out: list[str], colours: dict[str, str]) -> plt.Figure:
    """Partial pooling: the fleet sets what chemistries are like, and each chemistry what its cells are like.

    A held-out cell is joined to its chemistry by a dashed line: a new cell starts from the chemistry it belongs to.

    Args:
        chemistry_of: Chemistry of each cell, in the order to be drawn.
        held_out: Cells kept back for testing, drawn with a dashed ring.
        colours: Colour of each chemistry.

    Returns:
        The figure.
    """
    fig, ax = _panel()
    cells = _layout(chemistry_of, held_out)
    names = list(dict.fromkeys(chemistry_of.values()))
    centres = {name: float(np.mean([c["x"] for c in cells if c["chemistry"] == name])) for name in names}
    middle = PANEL / 2
    for name in names:
        colour = colours[name]
        _line(ax, (middle, TOP), (centres[name], up(45.5)), SLATE, 0.7)
        for cell in cells:
            if cell["chemistry"] == name:
                _line(
                    ax,
                    (centres[name], up(42.5)),
                    (cell["x"], 20.0),
                    colour if cell["held"] else SLATE,
                    0.7 if cell["held"] else 0.45,
                    dashed=cell["held"],
                )
    _card(ax, middle - 20, TOP, 40.0, 13.0, face=PALE_BLUE, edge=tint(BLUE, 0.55))
    _glyph(ax, (middle - 14.5, TOP + 6.5), "boxes", 10.0, SLATE)
    _text(ax, (middle - 9.0, TOP + 6.5), "Fleet", INK, NOTE - 1.0, MEDIUM, ha="left", va="center")
    for name in names:
        _badge(ax, (centres[name], up(44.0)), "layers-fill", colours[name], radius=3.0, size=7.5)
        side = -1 if name == names[0] else 1
        _text(
            ax,
            (centres[name] + side * 4.5, up(44.0)),
            name,
            INK,
            NOTE - 1.4,
            MEDIUM,
            ha="right" if side < 0 else "left",
            va="center",
        )
    _batteries(ax, cells, colours, 15.0)
    _note(ax, "Cells stay near their chemistry;\na new cell starts there")
    return plt.close(fig) or fig


def _decision_scene(
    steps: list[tuple[str, str, str]], leave: tuple[str, str, str], act: tuple[str, str, str], axis: str
) -> plt.Figure:
    """Three steps, then a probability axis split at the threshold ``alpha`` into the two actions.

    Args:
        steps: Icon, title and note of the three steps.
        leave: Icon, title and note of the action below the threshold.
        act: Icon, title and note of the action above the threshold.
        axis: Label of the probability axis.

    Returns:
        The figure.
    """
    fig, ax = _canvas(66.0)
    top, card_width, card_height = 58.0, 33.0, 21.0
    gap = (WIDTH - 4.0 - 3 * card_width) / 2
    for index, (name, first, second) in enumerate(steps):
        left = 2.0 + index * (card_width + gap)
        _card(ax, left, top - card_height, card_width, card_height)
        _glyph(ax, (left + 6.5, top - 7.5), name, 14.0, BLUE)
        _text(ax, (left + 12.5, top - 7.5), first, INK, NOTE, MEDIUM, ha="left", va="center")
        _text(ax, (left + 3.0, top - 15.0), second, SLATE, NOTE - 1.4, ha="left", va="center", linespacing=1.4)
        if index < 2:
            _arrow(
                ax,
                (left + card_width + 0.6, top - card_height / 2),
                (left + card_width + gap - 0.6, top - card_height / 2),
            )
    left, right, base, band = 6.0, 114.0, 12.0, 14.0
    cut = left + 0.32 * (right - left)  # an illustrative alpha
    ax.add_patch(Rectangle((left, base), cut - left, band, facecolor=tint(SLATE, 0.88), edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((cut, base), right - cut, band, facecolor=tint(BLUE, 0.84), edgecolor="none", zorder=1))
    _line(ax, (cut, base), (cut, base + band + 3.0), colour=ORANGE, width=1.6, dashed=True)
    _text(ax, (cut, base + band + 5.0), r"$\alpha = C / L$", ORANGE_TEXT, NOTE, MEDIUM, ha="center", va="center")
    for (name, title, note), x_icon, colour in ((leave, left + 5.0, SLATE), (act, cut + 6.0, BLUE)):
        _glyph(ax, (x_icon, base + band / 2), name, 12.0, colour)
        _text(ax, (x_icon + 5.0, base + band / 2 + 2.6), title, INK, NOTE - 0.6, MEDIUM, ha="left", va="center")
        _text(ax, (x_icon + 5.0, base + band / 2 - 2.8), note, SLATE, NOTE - 1.4, ha="left", va="center")
    for position, label in ((left, "0"), (right, "1")):
        _text(ax, (position, base - 3.2), label, SLATE, NOTE - 1.0, ha="center", va="center")
    _text(ax, ((left + right) / 2, base - 3.2), axis, SLATE, NOTE - 1.0, ha="center", va="center")
    return plt.close(fig) or fig


def decision() -> plt.Figure:
    """The decision of an operator: three steps, then the probability axis split at the threshold ``alpha``.

    The cost ``C`` of retiring and the loss ``L`` of a cell left in service while below the threshold enter only through
    their ratio ``alpha``; retiring is the cheaper choice when the probability exceeds it.

    Returns:
        The figure.
    """
    return _decision_scene(
        [
            ("clipboard2-pulse", "Inspect", "measure the cell"),
            ("bar-chart-line", "Predict", "probability p that\nthe cell is below 80%"),
            ("signpost-split", "Compare", r"$p$ with $\alpha = C / L$"),
        ],
        ("exclamation-triangle", "Leave in service", "risk the loss L"),
        ("arrow-repeat", "Retire the cell", "pay the cost C"),
        "Probability p that the cell is below 80%",
    )


#: The nine steps of a Bayesian analysis: the question of each, its icon, its name and what it is in the onset analysis.
STEPS = (
    ("What is decided?", "signpost-split", "Decision", "False start F, delay W"),
    ("What do the data hide?", "table", "Data", "Onset day, censored"),
    ("How do the data arise?", "graph-up", "Likelihood", "Weibull with censoring"),
    ("What is believed first?", "sliders", "Priors", "Prior predictive check"),
    ("What do the data say?", "bullseye", "Posterior", "Slope in days per SD"),
    ("Could it make the data?", "check2-circle", "Checks", "Simulated censoring, LOO"),
    ("What must be relaxed?", "arrows-expand", "Expansion", "Season effect, shapes"),
    ("Which action is best?", "calendar-check", "Action", "Day of least loss"),
    ("Does it hold on new data?", "clipboard2-check", "Test", "Held-out seasons"),
)
STATES = ("here", "done", "next", "later")


def workflow(states: dict[int, str] | None = None) -> plt.Figure:
    """The nine steps of a Bayesian analysis as a spine of questions, each with a card, after the workflow of Book 1.

    The questions run down the left and are joined by arrows, a card on the right gives the name of each step and what
    it is in the onset analysis, a dashed box surrounds the steps that build the model, and a dashed loop leads from
    the expansion back to the likelihood, since a check that fails sends the analysis back to the model. The colour of a
    step says where it is treated: blue for the post that shows the figure, a grey fill for an earlier post, white for
    the next post and a dashed outline for a later one.

    Args:
        states: The state of each step, ``"here"``, ``"done"``, ``"next"`` or ``"later"``, keyed by the number of the
            step from 1 to 9; ``None`` marks every step as ``"next"``.

    Returns:
        The figure.

    Raises:
        ValueError: If a key is not a step or a state is not one of ``STATES``.
    """
    states = dict.fromkeys(range(1, 10), "next") if states is None else dict(states)
    if set(states) != set(range(1, 10)) or not set(states.values()) <= set(STATES):
        raise ValueError(f"states must give each step 1 to 9 one of {STATES}")
    fig, ax = _canvas(104.0)
    pitch, spine_left, spine_width, box = 10.2, 12.0, 54.0, 8.4
    card_left, card_width = 70.0, 48.0
    ys = [97.0 - index * pitch for index in range(9)]
    ax.add_patch(
        FancyBboxPatch(
            (10.0, ys[6] - 5.6),
            58.0,
            ys[2] - ys[6] + 11.2,
            boxstyle="round,pad=0,rounding_size=2.4",
            facecolor=tint(SLATE, 0.96),
            edgecolor=HAIRLINE,
            linewidth=STROKE * 0.6,
            linestyle="--",
            zorder=0,
        )
    )
    look = {
        "here": (BLUE, BLUE, WHITE, "solid", WHITE),
        "done": (tint(SLATE, 0.88), SLATE, INK, "solid", SLATE),
        "next": (WHITE, SLATE, INK, "solid", SLATE),
        "later": (WHITE, HAIRLINE, tint(SLATE, 0.3), "dashed", tint(SLATE, 0.3)),
    }
    for index, (question, name, title, note) in enumerate(STEPS):
        y, state = ys[index], states[index + 1]
        face, edge, ink, dash, number = look[state]
        ax.add_patch(
            FancyBboxPatch(
                (spine_left, y - box / 2),
                spine_width,
                box,
                boxstyle="round,pad=0,rounding_size=1.6",
                facecolor=face,
                edgecolor=edge,
                linewidth=STROKE * 1.1,
                linestyle=(0, (3, 2)) if dash == "dashed" else "solid",
                zorder=3,
            )
        )
        _glyph(ax, (spine_left + 4.6, y), name, 10.0, ink if state != "next" else BLUE, zorder=5)
        _text(ax, (spine_left + 9.6, y - 0.1), question, ink, NOTE - 1.0, MEDIUM, ha="left", va="center", zorder=5)
        ax.add_patch(
            FancyBboxPatch(
                (card_left, y - box / 2),
                card_width,
                box,
                boxstyle="round,pad=0,rounding_size=1.6",
                facecolor=WHITE,
                edgecolor=BLUE if state == "here" else HAIRLINE,
                linewidth=STROKE * (1.1 if state == "here" else 0.7),
                zorder=3,
            )
        )
        _text(
            ax,
            (card_left + 4.2, y),
            str(index + 1),
            BLUE if state == "here" else number,
            LABEL,
            TEXT,
            ha="center",
            va="center",
            zorder=5,
        )
        _line(ax, (card_left + 8.0, y - 3.0), (card_left + 8.0, y + 3.0), HAIRLINE)
        _text(ax, (card_left + 10.5, y + 1.5), title, INK, NOTE - 1.0, MEDIUM, ha="left", va="center", zorder=5)
        _text(ax, (card_left + 10.5, y - 2.0), note, SLATE, NOTE - 1.8, TEXT, ha="left", va="center", zorder=5)
        _arrow(ax, (spine_left + spine_width, y), (card_left, y), SLATE)
        if index:
            _arrow(
                ax,
                (spine_left + spine_width / 2, ys[index - 1] - box / 2),
                (spine_left + spine_width / 2, y + box / 2),
                SLATE,
            )
    _line(ax, (spine_left, ys[6]), (7.5, ys[6]), SLATE, dashed=True)
    _line(ax, (7.5, ys[6]), (7.5, ys[2]), SLATE, dashed=True)
    _arrow(ax, (7.5, ys[2]), (spine_left, ys[2]), SLATE)
    _text(
        ax,
        (4.0, (ys[2] + ys[6]) / 2),
        "Relax and refit",
        SLATE,
        NOTE - 1.4,
        TEXT,
        ha="center",
        va="center",
        rotation=90,
    )
    swatches = (
        ("here", "This post", 8.0),
        ("done", "Earlier post", 33.0),
        ("next", "Next post", 60.0),
        ("later", "Later", 86.0),
    )
    for state, text, left in swatches:
        face, edge, _, dash, _ = look[state]
        ax.add_patch(
            FancyBboxPatch(
                (left, 2.4),
                5.0,
                3.4,
                boxstyle="round,pad=0,rounding_size=0.8",
                facecolor=face,
                edgecolor=edge,
                linewidth=STROKE * 0.8,
                linestyle=(0, (3, 2)) if dash == "dashed" else "solid",
                zorder=3,
            )
        )
        _text(ax, (left + 7.0, 4.1), text, SLATE, NOTE - 1.6, TEXT, ha="left", va="center")
    return plt.close(fig) or fig


def _sky(ax: plt.Axes, left: float, bottom: float, width: float, height: float, top: str, base: str) -> None:
    """A vertical gradient from ``top`` to ``base`` inside a rounded panel."""
    frame = FancyBboxPatch(
        (left, bottom), width, height, boxstyle="round,pad=0,rounding_size=1.6", facecolor="none", edgecolor="none"
    )
    ax.add_patch(frame)
    ramp = LinearSegmentedColormap.from_list("sky", [base, top])
    image = ax.imshow(
        np.linspace(0, 1, 256).reshape(-1, 1),
        cmap=ramp,
        extent=(left, left + width, bottom, bottom + height),
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=0,
    )
    image.set_clip_path(frame)
    ax.set_xlim(0, WIDTH)  # imshow resets the limits
    ax.set_ylim(0, bottom + height + (ax.get_ylim()[1] - bottom - height if ax.get_ylim()[1] > bottom + height else 0))


def _cloud(ax: plt.Axes, x: float, y: float, scale: float = 1.0) -> None:
    """A cloud of overlapping circles, white with a thin slate edge."""
    puffs = [(-5.0, -0.8, 3.4), (-1.6, 1.4, 4.4), (2.6, 0.8, 3.9), (5.6, -1.0, 3.0), (0.4, -1.8, 4.6)]
    for dx, dy, radius in puffs:  # edges first, then fills, so that the outline shows only on the outside
        ax.add_patch(
            Circle(
                (x + dx * scale, y + dy * scale),
                radius * scale,
                facecolor=WHITE,
                edgecolor=SLATE,
                linewidth=0.7,
                zorder=4,
            )
        )
    for dx, dy, radius in puffs:
        ax.add_patch(
            Circle((x + dx * scale, y + dy * scale), radius * scale * 0.97, facecolor=WHITE, edgecolor="none", zorder=5)
        )


def _rain(ax: plt.Axes, x: float, top: float, bottom: float, spread: float = 5.5) -> None:
    """Slanted rain streaks that grow lighter towards the ground."""
    count = 6
    for k in range(count):
        offset = -spread + 2 * spread * k / (count - 1)
        length = 3.2 + 0.7 * (k % 2)
        start = top - (k % 3) * 1.4
        for step in range(3):
            y = start - step * (length + 2.6)
            if y - length < bottom:
                break
            ax.plot(
                [x + offset - 0.5 * step, x + offset - 0.5 * step - 0.9],
                [y, y - length],
                color=tint(BLUE, 0.25 + 0.2 * step),
                linewidth=STROKE * 1.1,
                solid_capstyle="round",
                zorder=3,
            )


def _plant(ax: plt.Axes, x: float, ground: float, height: float = 3.2) -> None:
    """A crop seedling: a short stem with two pairs of leaves that lean outwards."""
    ax.plot([x, x], [ground, ground + height], color=SLATE, linewidth=STROKE * 0.8, zorder=4, solid_capstyle="round")
    for level, reach in ((0.45, 1.5), (0.8, 1.2)):
        for side in (-1, 1):
            ax.plot(
                [x, x + side * reach], [ground + height * level, ground + height * level + 0.9 * reach],
                color=SLATE, linewidth=STROKE * 0.8, zorder=4, solid_capstyle="round",
            )  # fmt: skip


def _hut(ax: plt.Axes, x: float, ground: float) -> None:
    """A farmhouse: walls, a pitched roof, a window and a door."""
    ax.add_patch(
        Rectangle((x - 3.6, ground), 7.2, 4.6, facecolor=WALL, edgecolor=SLATE, linewidth=STROKE * 0.8, zorder=4)
    )
    ax.add_patch(
        Polygon(
            [(x - 4.4, ground + 4.6), (x, ground + 8.2), (x + 4.4, ground + 4.6)],
            facecolor=SLATE,
            edgecolor="none",
            zorder=5,
        )
    )
    ax.add_patch(Rectangle((x - 2.6, ground + 1.7), 1.7, 1.5, facecolor=tint(BLUE, 0.6), edgecolor="none", zorder=5))
    ax.add_patch(Rectangle((x + 0.7, ground), 1.7, 3.0, facecolor=HAIRLINE, edgecolor="none", zorder=5))


def _pool(ax: plt.Axes, xy: tuple[float, float], colour: str, radius: float) -> None:
    """A patch of sea surface seen at a slant, a soft glow of nested pale ellipses."""
    for step, amount in enumerate((0.9, 0.84, 0.77, 0.7)):
        scale = 1.0 - 0.2 * step
        ax.add_patch(
            Ellipse(
                xy,
                2 * radius * scale,
                0.46 * 2 * radius * scale,
                facecolor=tint(colour, amount),
                edgecolor="none",
                zorder=1,
            )
        )


def _waves(ax: plt.Axes, left: float, right: float, levels: tuple[float, ...]) -> None:
    """Thin wave lines across the sea."""
    x = np.linspace(left, right, 200)
    for index, y in enumerate(levels):
        ax.plot(
            x,
            y + 0.45 * np.sin((x - left) * 0.62 + index * 1.3),
            color=tint(BLUE, 0.55),
            linewidth=STROKE * 0.6,
            zorder=2,
        )


def _sun(ax: plt.Axes, xy: tuple[float, float], radius: float = 2.4) -> None:
    """A sun: a disc with eight short rays, in the highlight colour."""
    ax.add_patch(Circle(xy, radius, facecolor=ORANGE, edgecolor="none", zorder=5))
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        direction = np.array([np.cos(angle), np.sin(angle)])
        start, end = np.array(xy) + direction * (radius + 0.9), np.array(xy) + direction * (radius + 2.3)
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=ORANGE,
            linewidth=STROKE * 1.1,
            solid_capstyle="round",
            zorder=5,
        )


def _flow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], bend: float, colour: str) -> None:
    """A curved flow with arrowheads that grow smaller along the way, as the moisture spreads inland."""
    t = np.linspace(0, 1, 60)
    control = ((start[0] + end[0]) / 2, max(start[1], end[1]) + bend)
    x = (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * control[0] + t**2 * end[0]
    y = (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * control[1] + t**2 * end[1]
    ax.plot(x, y, color=colour, linewidth=STROKE * 1.2, solid_capstyle="round", zorder=3)
    for position, size in ((0.34, 8.5), (0.62, 7.0), (0.9, 5.5)):
        k = int(position * (len(t) - 1))
        ax.add_patch(
            FancyArrowPatch(
                (x[k - 1], y[k - 1]),
                (x[k], y[k]),
                arrowstyle="-|>",
                mutation_scale=size,
                color=colour,
                linewidth=STROKE * 1.2,
                zorder=4,
            )
        )


def dipole() -> plt.Figure:
    """The Indian Ocean dipole as one scene: a warm west and a cool east, moisture towards the land, rain on the fields.

    The dipole mode index is the difference between the sea surface temperature of the west and of the east of the
    Indian Ocean. When the west is the warmer, more moisture is drawn towards East Africa and the season brings more
    rain. The scene is symbolic: it has no axes and no numbers. Only the warm west carries the highlight colour.

    Returns:
        The figure.
    """
    fig, ax = _canvas(72.0)
    ground, sea_top = 16.0, 27.0
    _sky(ax, 2.0, ground - 2.0, WIDTH - 4.0, 70.0 - ground, tint(BLUE, 0.9), WHITE)
    ax.set_ylim(0, 72.0)
    # the land: hills behind, a ground band, a farmhouse and rows of seedlings
    x = np.linspace(2.0, 48.0, 80)
    ridge = ground + 4.5 + 3.2 * np.sin((x - 2.0) / 7.0) + 1.5 * np.sin((x - 2.0) / 3.1)
    ax.fill_between(x, ground, ridge, facecolor=tint(SLATE, 0.84), edgecolor="none", zorder=1)
    ax.add_patch(Rectangle((2.0, ground - 2.0), 46.0, 2.0, facecolor=tint(SLATE, 0.6), edgecolor="none", zorder=3))
    _hut(ax, 9.0, ground)
    for position in np.arange(18.0, 46.0, 4.8):
        _plant(ax, position, ground)
    # the sea: a band with waves, and the two patches of sea surface
    ax.add_patch(
        Rectangle(
            (50.0, ground - 2.0), 68.0, sea_top - ground + 2.0, facecolor=tint(BLUE, 0.9), edgecolor="none", zorder=0.5
        )
    )
    _waves(ax, 50.0, 118.0, (ground + 1.0, ground + 4.5, ground + 8.0))
    warm, cool = (68.0, ground + 5.2), (102.0, ground + 5.2)
    _pool(ax, warm, ORANGE, 15.0)
    _pool(ax, cool, BLUE, 15.0)
    for centre, name, colour in ((warm, "thermometer-high", ORANGE), (cool, "thermometer-low", BLUE)):
        _line(ax, (centre[0], centre[1] + 3.2), (centre[0], centre[1] + 9.0), SLATE, 0.5, dashed=True)
        _glyph(ax, (centre[0], centre[1] + 12.5), name, 17.0, colour)
    _sun(ax, (warm[0] - 9.0, 58.0))
    # moisture drawn from the warm west to the cloud, and the rain that follows
    _flow(ax, (warm[0] - 9.0, ground + 9.0), (32.0, 51.0), 14.0, BLUE)
    _cloud(ax, 22.0, 54.0, 1.15)
    _rain(ax, 20.0, 47.5, ground + 6.0)
    # the names, with a grey line each, and the bracket that is the dipole
    names = (
        (24.0, "East Africa", "rain on the fields"),
        (warm[0], "Warm west", "warmer than usual"),
        (cool[0], "Cool east", "cooler than usual"),
    )
    for x_name, name, note in names:
        _text(ax, (x_name, 11.0), name, INK, NOTE, MEDIUM, ha="center", va="center")
        _text(ax, (x_name, 7.2), note, SLATE, NOTE - 1.6, ha="center", va="center")
    left_end, right_end = warm[0] - 8.0, cool[0] + 8.0
    _line(ax, (left_end, 4.2), (right_end, 4.2), SLATE, 0.7)
    for end in (left_end, right_end):
        _line(ax, (end, 4.2), (end, 5.8), SLATE, 0.7)
    _text(
        ax,
        ((warm[0] + cool[0]) / 2, 1.6),
        "Dipole: west minus east",
        SLATE,
        NOTE - 1.2,
        MEDIUM,
        ha="center",
        va="center",
    )
    return plt.close(fig) or fig
