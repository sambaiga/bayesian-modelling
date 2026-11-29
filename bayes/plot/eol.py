"""Figures of the time-to-end-of-life study: the records of a stopped test, the two models and how well they predict.

Every function takes tidy data frames and returns a Lets-Plot figure; none reads a model or a file. Colour is by role:
the first chemistry is blue, the second orange, the reference slate and what the test did not see grey.
"""

from __future__ import annotations

from lets_plot import (
    aes,
    element_blank,
    element_text,
    geom_density,
    geom_hline,
    geom_line,
    geom_point,
    geom_ribbon,
    geom_segment,
    geom_vline,
    ggplot,
    labs,
    scale_color_manual,
    scale_fill_manual,
    scale_linetype_manual,
    scale_x_continuous,
    scale_y_continuous,
    scale_y_discrete,
    theme,
)
import numpy as np
import pandas as pd

from .hierarchy import label, peak, tint
from .theme import GREY, INK, SLATE, canvas, site_theme


def _order(table: pd.DataFrame, colours: dict[str, str]) -> list[str]:
    """Cells grouped by chemistry in the order of ``colours``, each group by end of life."""
    rank = {name: index for index, name in enumerate(colours)}
    ordered = table.assign(rank=table["CellType"].map(rank)).sort_values(["rank", "eol"], ascending=[True, True])
    return ordered["cell"].tolist()


def stops(table: pd.DataFrame, stop: float, colours: dict[str, str]):  # noqa: ANN201
    """The records of a test that stops at a cycle: crossings that were seen and cells that were still running.

    A filled point is a crossing that the test saw. A hollow point at the stop is a cell that was still in service, and
    the dashed grey line runs on to the end of life that the test did not see.

    Args:
        table: Rows with ``cell``, ``CellType``, ``eol``, ``time`` and ``event``, from ``bayes.survival.truncate``.
        stop: The cycle at which the test stops.
        colours: Colour of each chemistry.

    Returns:
        The figure.
    """
    order = _order(table, colours)
    rows = table.assign(colour=table["CellType"], start=0.0)
    hidden = rows[~rows["event"]]
    seen = rows[rows["event"]]
    plot = (
        ggplot(rows, aes(y="cell"))
        + geom_segment(aes(x="start", xend="time", y="cell", yend="cell", color="colour"), size=1.1)
        + geom_segment(
            aes(x="time", xend="eol", y="cell", yend="cell"),
            data=hidden,
            color=GREY,
            linetype="dashed",
            size=0.8,
        )
        + geom_point(aes("eol", "cell"), data=hidden, color=GREY, shape=21, fill="white", size=2.2, stroke=0.8)
        + geom_point(aes("time", "cell", color="colour"), data=seen, size=3.2)
        + geom_point(aes("time", "cell"), data=hidden, color=INK, shape=21, fill="white", size=3.2, stroke=1.0)
        + geom_vline(xintercept=stop, color=SLATE, linetype="dashed", size=0.6)
        + label(pd.DataFrame({"x": [stop + 60], "y": [order[0]], "label": ["Test stops"]}), SLATE, size=5.0)
        + scale_color_manual(values=colours)
        + scale_y_discrete(limits=order[::-1])
        + scale_x_continuous(limits=[0, float(rows["eol"].max()) * 1.05], breaks=[0, 500, 1000, 1500])
        + labs(x="Cycle", y="")
        + site_theme()
        + canvas(330, 300)
    )
    return plot


def prior_lifetimes(prior: np.ndarray, observed: np.ndarray, colour: str):  # noqa: ANN201
    """The lifetimes that the priors imply, against the end of life of the cells that were observed.

    Args:
        prior: Draws of the prior predictive lifetime in cycles.
        observed: The observed end of life of each cell in cycles.
        colour: Colour of the observed points.

    Returns:
        The figure.
    """
    low, high = np.percentile(prior, [1.0, 96.0])
    trimmed = pd.DataFrame({"value": prior[(prior >= low) & (prior <= high)]})
    mode, top = peak(trimmed["value"].to_numpy())
    points = pd.DataFrame({"x": np.asarray(observed, float), "y": 0.0})
    names = pd.DataFrame(
        {
            "x": [mode, float(np.median(observed))],
            "y": [top * 1.08, top * 0.12],
            "label": ["Prior", "Observed"],
        }
    )
    return (
        ggplot()
        + geom_density(aes("value"), data=trimmed, color=SLATE, fill=SLATE, alpha=0.2, size=1.0, trim=True)
        + geom_point(aes("x", "y"), data=points, color=colour, shape=21, fill="white", size=3.0, stroke=1.0)
        + label(names.iloc[[0]], INK, hjust=0.5, size=5.4)
        + label(names.iloc[[1]], colour, hjust=0.5, size=5.4)
        + scale_x_continuous(limits=[0, float(high)])
        + labs(x="Cycles to end of life", y="")
        + theme(axis_line_y=element_blank(), axis_text_y=element_blank(), axis_ticks_y=element_blank())
        + site_theme()
        + canvas(440, 300)
    )


def survival_bands(bands: pd.DataFrame, table: pd.DataFrame, stop: float, colours: dict[str, str]):  # noqa: ANN201
    """Posterior survival curve of each chemistry, with the crossings that the test saw marked on the axis.

    Args:
        bands: Rows with ``chemistry``, ``cycle``, ``median``, ``lower`` and ``upper``.
        table: Rows with ``CellType``, ``eol`` and ``event``, from ``bayes.survival.truncate``.
        stop: The cycle at which the test stopped.
        colours: Colour of each chemistry.

    Returns:
        The figure.
    """
    seen = table[table["event"]].assign(y=-0.04)
    middle = bands.reset_index(drop=True).assign(distance=lambda rows: (rows["median"] - 0.5).abs())
    names = middle.loc[middle.groupby("chemistry")["distance"].idxmin()]
    stagger = names["chemistry"].map({name: index for index, name in enumerate(colours)})
    names = names.assign(x=names["cycle"] + 40, y=names["median"] + (0.5 - stagger) * 0.1, label=names["chemistry"])
    plot = (
        ggplot(bands, aes("cycle"))
        + geom_vline(xintercept=stop, color=SLATE, linetype="dashed", size=0.6)
        + geom_ribbon(aes(ymin="lower", ymax="upper", group="chemistry", fill="chemistry"), size=0)
        + scale_fill_manual(values={name: tint(colour, 0.75) for name, colour in colours.items()})
        + geom_line(aes(y="median", group="chemistry", color="chemistry"), size=1.2)
        + scale_color_manual(values=colours)
        + label(names, INK, size=5.4)
    )
    if len(seen):  # a layer with no rows would fall back to the data of the plot
        plot += geom_point(aes("eol", "y", color="CellType"), data=seen, size=2.6)
    return (
        plot
        + scale_x_continuous(limits=[0, float(bands["cycle"].max()) + 260], breaks=[0, 500, 1000, 1500, 2000])
        + scale_y_continuous(limits=[-0.08, 1.0], breaks=[0, 0.25, 0.5, 0.75, 1.0])
        + labs(x="Cycle", y="Probability still in service")
        + site_theme()
        + canvas(330, 300)
    )


def paths(  # noqa: ANN201
    curves: pd.DataFrame,
    observed: pd.DataFrame,
    table: pd.DataFrame,
    stop: float,
    chemistry: str,
    colours: dict[str, str],
    loss: float = 20.0,
):
    """Fitted loss paths of one chemistry with the measurements seen and not seen, and the observed end of life.

    Args:
        curves: Rows with ``cell``, ``cycle`` and ``median`` for every cell.
        observed: Rows with ``cell``, ``cycle`` and ``loss`` for every cell, every measurement.
        table: Rows with ``cell``, ``CellType`` and ``eol`` for every cell.
        stop: The cycle at which the test stopped.
        chemistry: The chemistry to draw.
        colours: Colour of each chemistry.
        loss: The loss in points that defines the end of life.

    Returns:
        The figure.
    """
    colour = colours[chemistry]
    own = table[table["CellType"] == chemistry]
    cells = set(own["cell"])
    curves, observed = curves[curves["cell"].isin(cells)], observed[observed["cell"].isin(cells)]
    top, reach = loss * 1.6, 1500.0  # what lies beyond the axes is cut here, so that nothing is dropped silently
    observed = observed[(observed["loss"] <= top) & (observed["cycle"] <= reach)]
    curves = curves[(curves["median"] <= top) & (curves["cycle"] <= reach)]
    seen, unseen = observed[observed["cycle"] <= stop], observed[observed["cycle"] > stop]
    running = set(own.loc[own["eol"] > stop, "cell"])
    before = curves[curves["cycle"] <= stop]
    after = curves[(curves["cycle"] >= stop) & curves["cell"].isin(running)]  # only a running cell has a future
    ends = own.assign(y=loss)
    plot = (
        ggplot()
        + geom_hline(yintercept=loss, color=SLATE, linetype="dotted", size=0.5)
        + geom_vline(xintercept=stop, color=SLATE, linetype="dashed", size=0.6)
        + geom_point(aes("cycle", "loss", group="cell"), data=unseen, color=GREY, size=0.8)
        + geom_point(
            aes("cycle", "loss", group="cell"), data=seen, color=INK, shape=21, fill="white", size=0.9, stroke=0.4
        )
        + geom_line(aes("cycle", "median", group="cell"), data=before, color=colour, size=1.0)
        + geom_point(aes("eol", "y"), data=ends, color=INK, shape=23, fill="white", size=3.0, stroke=0.9)
    )
    if len(after):  # a chemistry whose cells have all crossed has no future to draw
        plot += geom_line(aes("cycle", "median", group="cell"), data=after, color=colour, size=0.9, linetype="dashed")
    return (
        plot
        + scale_y_continuous(limits=[-2, top], breaks=[0, 10, 20, 30])
        + scale_x_continuous(limits=[0, reach], breaks=[0, 500, 1000, 1500])
        + labs(x="Cycle", y="Capacity lost (points of state of health)")
        + site_theme()
        + canvas(440, 300)
    )


def intervals(  # noqa: ANN201
    scores: pd.DataFrame, stop: float, colours: dict[str, str], upto: float = 2000.0, width: int = 440
):
    """The 90% interval and median predicted for each running cell, against the end of life that it reached.

    A diamond is the observed end of life. An interval that runs past ``upto`` is cut there.

    Args:
        scores: Rows with ``cell``, ``CellType``, ``eol``, ``median``, ``lower`` and ``upper``, for one method.
        stop: The cycle at which the test stopped.
        colours: Colour of each chemistry.
        upto: Highest cycle drawn.
        width: Width of the figure in pixels, 330 when three are shown side by side.

    Returns:
        The figure.
    """
    rows = scores.assign(upper=scores["upper"].clip(upper=upto), median=scores["median"].clip(upper=upto))
    order = _order(scores, colours)
    return (
        ggplot(rows)
        + geom_vline(xintercept=stop, color=SLATE, linetype="dashed", size=0.6)
        + geom_segment(aes(x="lower", xend="upper", y="cell", yend="cell", color="CellType"), size=2.2, alpha=0.45)
        + geom_point(aes("median", "cell", color="CellType"), size=3.0)
        + geom_point(aes("eol", "cell"), color=INK, shape=23, fill="white", size=3.2, stroke=1.0)
        + scale_color_manual(values=colours)
        + scale_y_discrete(limits=order[::-1])
        + scale_x_continuous(limits=[stop - 60, upto], breaks=[500, 1000, 1500, 2000])
        + labs(x="Cycle", y="")
        + site_theme()
        + canvas(width, 300)
    )


def accuracy(  # noqa: ANN201
    summary: pd.DataFrame,
    value: str,
    ylabel: str,
    methods: dict[str, str],
    reference: float | None = None,
    linetypes: dict[str, str] | None = None,
):
    """One measure of the predictions of each method against the cycle at which the test stopped.

    Args:
        summary: Rows with ``stop``, ``method`` and the column ``value``.
        value: Name of the column to draw.
        ylabel: Label of the vertical axis.
        methods: Colour of each method; the first is drawn solid and the others dashed.
        reference: A level to mark with a dotted line, such as the nominal coverage.
        linetypes: Line type of each method; by default the first is solid and the others dashed.

    Returns:
        The figure, with its key in one row below the axis.
    """
    names = list(methods)
    plot = ggplot(summary, aes("stop", value, color="method", linetype="method"))
    if reference is not None:
        plot += geom_hline(yintercept=reference, color=SLATE, linetype="dotted", size=0.5)
    return (
        plot
        + geom_line(size=1.2)
        + geom_point(size=2.6)
        + scale_color_manual(values=methods)
        + scale_linetype_manual(
            values=linetypes or {name: "solid" if index == 0 else "dashed" for index, name in enumerate(names)}
        )
        + scale_x_continuous(breaks=sorted(summary["stop"].unique()))
        + labs(x="Cycle at which the test stops", y=ylabel)
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank(), axis_title_y=element_text(size=10))
        + canvas(330, 300)
    )


def censoring_bias(study: pd.DataFrame, methods: dict[str, str], names: dict[str, str]):  # noqa: ANN201
    """Median estimate of the B10 life by each way of using the running cells, against the stop, and the true value.

    Args:
        study: The output of :func:`bayes.censoring.bias_study`, with ``stop``, ``method``, ``median`` and ``truth``.
        methods: Colour of each method name of the study; the first is drawn solid and the others dashed.
        names: Label of each method name of the study.

    Returns:
        The figure, with its key in one row below the axis; the dotted line is the true life.
    """
    rows = study.assign(label=study["method"].map(names))
    colours = {names[key]: colour for key, colour in methods.items()}
    truth = float(study["truth"].iloc[0])
    return (
        ggplot(rows, aes("stop", "median", color="label", linetype="label"))
        + geom_hline(yintercept=truth, color=INK, linetype="dotted", size=0.6)
        + geom_line(size=1.2)
        + geom_point(size=2.6)
        + scale_color_manual(values=colours)
        + scale_linetype_manual(
            values={names[key]: "solid" if index == 0 else "dashed" for index, key in enumerate(methods)}
        )
        + scale_x_continuous(breaks=sorted(study["stop"].unique()))
        + labs(x="Cycle at which the test stops", y="Estimated B10 life (cycles)")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank(), axis_title_y=element_text(size=10))
        + canvas(440, 300)
    )


def knee(ratios: pd.DataFrame, table: pd.DataFrame, colours: dict[str, str]):  # noqa: ANN201
    """Slope of the loss near the end of life divided by its slope at the stop, one point for each running cell.

    A point to the right of the dotted line at 1 is a cell that declined faster near its end of life than when the test
    stopped, which is the knee that no early measurement shows.

    Args:
        ratios: The output of :func:`bayes.baseline.slope_ratio`, with ``cell`` and ``ratio``.
        table: Rows with ``cell``, ``CellType`` and ``eol``.
        colours: Colour of each chemistry.

    Returns:
        The figure.
    """
    rows = ratios.merge(table[["cell", "CellType", "eol"]], on="cell")
    order = _order(rows, colours)
    return (
        ggplot(rows)
        + geom_vline(xintercept=1.0, color=SLATE, linetype="dotted", size=0.6)
        + geom_point(aes("ratio", "cell", color="CellType"), size=3.4)
        + scale_color_manual(values=colours)
        + scale_y_discrete(limits=order[::-1])
        + scale_x_continuous(limits=[0, max(4.0, float(rows["ratio"].max()) * 1.1)])
        + labs(x="Slope near the end of life divided by slope at the stop", y="")
        + site_theme()
        + canvas(440, 300)
    )


def prior_rating(rows: pd.DataFrame, observed: dict[str, float], colours: dict[str, str], upto: float = 3000.0):  # noqa: ANN201
    """Median and 90% interval of the B10 life of each chemistry under each prior of the Weibull shape.

    A diamond is the 10% quantile of the lives that the cells of the chemistry reached. An interval that runs past
    ``upto`` is cut there.

    Args:
        rows: Rows with ``prior`` (a label), ``chemistry``, ``lower``, ``median`` and ``upper``.
        observed: The 10% quantile of the observed lives of each chemistry.
        colours: Colour of each chemistry.
        upto: Highest cycle drawn.

    Returns:
        The figure.
    """
    data = rows.assign(upper=rows["upper"].clip(upper=upto), median=rows["median"].clip(upper=upto))
    data["y"] = data["prior"] + " · " + data["chemistry"]
    marks = pd.DataFrame(
        {
            "y": [f"{p} · {c}" for p in rows["prior"].unique() for c in observed],
            "x": list(observed.values()) * rows["prior"].nunique(),
        }
    )
    order = [f"{p} · {c}" for p in rows["prior"].unique() for c in colours]
    return (
        ggplot(data)
        + geom_segment(aes(x="lower", xend="upper", y="y", yend="y", color="chemistry"), size=2.2, alpha=0.45)
        + geom_point(aes("median", "y", color="chemistry"), size=3.0)
        + geom_point(aes("x", "y"), data=marks, color=INK, shape=23, fill="white", size=3.2, stroke=1.0)
        + scale_color_manual(values=colours)
        + scale_y_discrete(limits=order[::-1])
        + scale_x_continuous(limits=[0, upto], breaks=[0, 1000, 2000, 3000])
        + labs(x="B10 life (cycles)", y="")
        + site_theme()
        + canvas(440, 300)
    )
