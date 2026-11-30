"""Figures of the time-to-end-of-life study: the records of a stopped test, the two models and how well they predict.

Every function takes tidy data frames and returns a Lets-Plot figure; none reads a model or a file. Colour is by role:
the first chemistry is blue, the second orange, the reference slate and what the test did not see grey.
"""

from __future__ import annotations

from lets_plot import (
    aes,
    element_blank,
    element_text,
    geom_abline,
    geom_density,
    geom_hline,
    geom_line,
    geom_point,
    geom_ribbon,
    geom_segment,
    geom_vline,
    ggplot,
    guide_legend,
    guides,
    labs,
    scale_color_manual,
    scale_fill_manual,
    scale_linetype_manual,
    scale_size_manual,
    scale_x_continuous,
    scale_y_continuous,
    scale_y_discrete,
    theme,
)
import numpy as np
import pandas as pd

from .hierarchy import label, peak, tint
from .theme import GREY, INK, SLATE, canvas, site_theme

SUBJECT_WEIGHT, OTHER_WEIGHT = 1.6, 1.0  # line weights of the series style: the subject is heavy, the others thin


def _series(plot, x: str, y: str, data: pd.DataFrame, colours: dict[str, str], linetypes: dict[str, str]):  # noqa: ANN001, ANN202
    """Draw the lines of a figure in the style of the series, with a key in one row below the axis.

    The first series is the subject: heavy, solid and in blue. The others are thin, in slate or ink and told apart by
    line type. Every point has a small hollow marker of its series colour, and the key carries the weight, the line type
    and the colour of each series, which share one name, one set of limits and one order.

    Args:
        plot: The figure so far, whose data frame has the column ``label`` with the name of the series.
        x: Column of the horizontal axis.
        y: Column of the vertical axis.
        data: Rows with ``x``, ``y`` and ``label``.
        colours: Colour of each series, in the order drawn; the first is the subject.
        linetypes: Line type of each series.

    Returns:
        The figure with the lines, the scales and the key.
    """
    names = list(colours)
    weights = {name: SUBJECT_WEIGHT if index == 0 else OTHER_WEIGHT for index, name in enumerate(names)}
    return (
        plot
        + geom_line(aes(x, y, color="label", linetype="label", size="label"), data=data)
        + geom_point(
            aes(x, y, color="label"), data=data, shape=21, fill="white", size=1.5, stroke=0.7, show_legend=False
        )
        + scale_color_manual(values=colours, limits=names)
        + scale_linetype_manual(values=linetypes, limits=names)
        + scale_size_manual(values=weights, limits=names)
        + guides(color=guide_legend(nrow=1), linetype=guide_legend(nrow=1), size=guide_legend(nrow=1))
        + theme(legend_position="bottom", legend_title=element_blank(), axis_title_y=element_text(size=10))
    )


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
    ylim: tuple[float, float] | None = None,
    xlabel: str = "Cycle at which the test stops",
    reference_label: str = "",
):
    """One measure of the predictions of each method against the cycle at which the test stopped.

    Args:
        summary: Rows with ``stop``, ``method`` and the column ``value``.
        value: Name of the column to draw.
        ylabel: Label of the vertical axis.
        methods: Colour of each method; the first is the subject, heavy and solid, and the others are thin.
        reference: A level to mark with a dotted line, such as the nominal coverage.
        linetypes: Line type of each method; by default the first is solid and the others dashed.
        ylim: Limits of the vertical axis; a point outside them is not drawn, so the text must say so.
        xlabel: Label of the horizontal axis.
        reference_label: Text that names the dotted reference line, set under it at the right end of the axis.

    Returns:
        The figure, with its key in one row below the axis.
    """
    names = list(methods)
    types = linetypes or {name: "solid" if index == 0 else "dashed" for index, name in enumerate(names)}
    data = summary.assign(label=summary["method"])
    plot = ggplot()
    if reference is not None:
        plot += geom_hline(yintercept=reference, color=SLATE, linetype="dotted", size=0.5)
        if reference_label:
            pad = 0.05 * float(summary[value].max() - summary[value].min())
            note = pd.DataFrame(
                {"x": [float(summary["stop"].max())], "y": [reference - pad], "label": [reference_label]}
            )
            plot += label(note, INK, 1.0, 4.8)
    return (
        _series(plot, "stop", value, data, methods, types)
        + scale_x_continuous(breaks=sorted(summary["stop"].unique()))
        + (scale_y_continuous(limits=list(ylim)) if ylim else scale_y_continuous())
        + labs(x=xlabel, y=ylabel)
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank(), axis_title_y=element_text(size=10))
        + canvas(330, 300)
    )


def censoring_bias(  # noqa: ANN201
    study: pd.DataFrame, methods: dict[str, str], names: dict[str, str], value: str = "median"
):
    """Median estimate of the B10 life by each way of using the running cells, against the stop, and the true value.

    Args:
        study: The output of :func:`bayes.censoring.bias_study`, with ``stop``, ``method``, ``median`` and ``truth``.
        methods: Colour of each method name of the study; the first is the subject, heavy and solid.
        names: Label of each method name of the study.
        value: ``median`` for the median estimate, with the true life as a dotted line, or ``above`` for the share of
            batches whose estimate exceeds the truth, with a dotted line at one half, the level of an estimate that is
            as often too high as too low.

    Returns:
        The figure, with its key in one row below the axis.
    """
    colours = {names[key]: colour for key, colour in methods.items()}
    types = {names[key]: "solid" if index == 0 else "dashed" for index, key in enumerate(methods)}
    data = study.assign(label=study["method"].map(names))
    reference, ylabel = (float(study["truth"].iloc[0]), "Estimated B10 life (cycles)")
    if value == "above":
        reference, ylabel = 0.5, "Share of batches above the true life"
    plot = ggplot() + geom_hline(yintercept=reference, color=SLATE, linetype="dotted", size=0.5)
    return (
        _series(plot, "stop", value, data, colours, types)
        + scale_x_continuous(breaks=sorted(study["stop"].unique()))
        + labs(x="Cycle at which the test stops", y=ylabel)
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank(), axis_title_y=element_text(size=10))
        + canvas(440, 300)
    )


def knee(slopes: pd.DataFrame, table: pd.DataFrame, colours: dict[str, str]):  # noqa: ANN201
    """Slope of the loss in the 100 cycles before the end of life against its slope at the stop, one point per cell.

    A point above the diagonal is a cell that declined faster near its end of life than when the test stopped, which
    is the knee that no early measurement shows; a point below it declined more slowly. The slopes are drawn in points
    of state of health per 100 cycles.

    Args:
        slopes: The output of :func:`bayes.baseline.slope_ratio`, with ``cell``, ``early`` and ``late`` in points per
            cycle.
        table: Rows with ``cell`` and ``CellType``.
        colours: Colour of each chemistry.

    Returns:
        The figure.
    """
    rows = slopes.merge(table[["cell", "CellType"]], on="cell").assign(
        early=lambda d: d["early"] * 100.0, late=lambda d: d["late"] * 100.0
    )
    upper = float(np.ceil(max(rows["early"].max(), rows["late"].max()) + 0.5))
    return (
        ggplot(rows)
        + geom_abline(slope=1.0, intercept=0.0, color=SLATE, linetype="dotted", size=0.6)
        + geom_point(aes("early", "late", color="CellType"), size=3.4)
        + scale_color_manual(values=colours)
        + scale_x_continuous(limits=[-1.0, upper])
        + scale_y_continuous(limits=[-1.0, upper])
        + labs(x="Slope at the stop (points per 100 cycles)", y="Slope before the end of life")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank())
        + canvas(440, 300)
    )


def quote_by_stop(  # noqa: ANN201
    rows: pd.DataFrame,
    chemistry: str,
    observed: float,
    priors: dict[str, str],
    upto: float = 2500.0,
    spread: float = 14.0,
):
    """Median and 90% interval of the quoted B10 life of one chemistry at each stop, under each prior of the shape.

    The three priors sit side by side at every stop. Where no cell has failed their intervals are wide and differ,
    because the prior decides the quote, and as cells fail the intervals narrow and meet. The dotted line is the 10%
    quantile of the lives that the cells of the chemistry reached. An interval that runs past ``upto`` is cut there.

    Args:
        rows: Rows with ``stop``, ``prior``, ``chemistry``, ``lower``, ``median`` and ``upper``.
        chemistry: The chemistry to draw.
        observed: The 10% quantile of its observed lives.
        priors: Colour of each prior, in the order drawn from left to right.
        upto: Highest cycle drawn.
        spread: Horizontal distance in cycles between the priors at one stop.

    Returns:
        The figure, with its key in one row below the axis.
    """
    names = list(priors)
    offset = {name: (index - (len(names) - 1) / 2.0) * spread for index, name in enumerate(names)}
    data = rows[rows["chemistry"] == chemistry].copy()
    data["x"] = data["stop"] + data["prior"].map(offset)
    data["upper"] = data["upper"].clip(upper=upto)
    return (
        ggplot(data)
        + geom_hline(yintercept=observed, color=INK, linetype="dotted", size=0.6)
        + geom_segment(aes(x="x", xend="x", y="lower", yend="upper", color="prior"), size=2.2, alpha=0.55)
        + geom_point(aes("x", "median", color="prior"), size=3.0)
        + scale_color_manual(values=priors, limits=names)
        + scale_x_continuous(breaks=sorted(data["stop"].unique()))
        + scale_y_continuous(limits=[0, upto])
        + labs(x="Cycle at which the test stops", y="Quoted B10 life (cycles)")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank(), axis_title_y=element_text(size=10))
        + canvas(440, 300)
    )


def skill_by_share(  # noqa: ANN201
    pooled: pd.DataFrame,
    bands: pd.DataFrame,
    labels: tuple[str, str],
    colours: tuple[str, str],
    other: pd.DataFrame | None = None,
    other_label: str = "",
    other_colour: str = INK,
    zero_label: str = "Rating at the stop",
):
    """Skill of a method against the proven life at each share of cells failed, for the cells and for random batches.

    The first line pools the running cells of the whole set and is the subject. The second is the median over random
    batches of a fixed size, with the band between the quartiles. The optional third line is another data set. The
    dotted line at zero is the proven life, named on the figure: below it the method does worse than rating at the stop.

    Args:
        pooled: Rows with ``share`` and ``skill``.
        bands: Rows with ``share``, ``median``, ``lower`` and ``upper`` over random batches.
        labels: Names of the pooled line and of the median of the batches, for the key.
        colours: Colour of each of the two lines.
        other: Rows with ``share`` and ``skill`` of a third line, such as another data set.
        other_label: Name of the third line in the key.
        other_colour: Colour of the third line.
        zero_label: Text that names the dotted line at zero.

    Returns:
        The figure, with its key in one row below the axis.
    """
    parts = [
        pd.DataFrame({"share": pooled["share"], "skill": pooled["skill"], "label": labels[0]}),
        pd.DataFrame({"share": bands["share"], "skill": bands["median"], "label": labels[1]}),
    ]
    palette = dict(zip(labels, colours, strict=True))
    types = {labels[0]: "solid", labels[1]: "dashed"}
    if other is not None:
        parts.append(pd.DataFrame({"share": other["share"], "skill": other["skill"], "label": other_label}))
        palette[other_label] = other_colour
        types[other_label] = "solid"
    lines = pd.concat(parts)
    low = float(min(lines["skill"].min(), bands["lower"].min()))
    high = max(float(lines["skill"].max()), 0.0) + 5.0
    note = pd.DataFrame({"x": [float(lines["share"].min())], "y": [high - 2.0], "label": [zero_label]})
    plot = (
        ggplot()
        + geom_hline(yintercept=0.0, color=SLATE, linetype="dotted", size=0.5)
        + geom_ribbon(aes(x="share", ymin="lower", ymax="upper"), data=bands, fill=tint(colours[1], 0.75), size=0)
        + label(note, INK, 0.0, 5.0)
    )
    return (
        _series(plot, "share", "skill", lines, palette, types)
        + scale_x_continuous(breaks=[0, 0.2, 0.4, 0.6, 0.8])
        + scale_y_continuous(limits=[low - 2.0, high])
        + labs(x="Share of the cells that have failed", y="Skill against the proven life")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank(), axis_title_y=element_text(size=10))
        + canvas(440, 300)
    )


def extrapolation(  # noqa: ANN201
    curve: pd.DataFrame, lines: pd.DataFrame, life: float, colour: str, loss: float = 20.0, upto: float = 2500.0
):
    """The loss of one cell with the straight line of each stop carried on to the end-of-life loss.

    The thin dark line is what the cell did. Each dashed blue line starts at its stop, which is named under it, and ends
    at the cycle where it reaches the end-of-life loss or at the edge of the axis; the hollow diamond is the observed
    end of life.

    Args:
        curve: Rows with ``cycle`` and ``loss`` for the cell.
        lines: The output of :func:`bayes.baseline.fitted_lines`, with ``stop``, ``loss0``, ``slope`` and ``crossing``.
        life: The observed end of life, in cycles.
        colour: Colour of the extrapolations.
        loss: The loss, in points, that defines the end of life.
        upto: Highest cycle drawn.

    Returns:
        The figure.
    """
    ends = lines.assign(
        end=lambda d: d["crossing"].clip(upper=upto),
        end_loss=lambda d: (d["loss0"] + d["slope"] * (d["crossing"].clip(upper=upto) - d["stop"])).clip(upper=loss),
    )
    marker = pd.DataFrame({"x": [life], "y": [loss]})
    stops = pd.DataFrame(
        {"x": lines["stop"], "y": lines["loss0"] - 3.2, "label": [f"Stop {int(v):,}" for v in lines["stop"]]}
    )
    named = pd.DataFrame({"x": [life - 40.0], "y": [loss + 1.6], "label": [f"End of life {int(life):,}"]})
    return (
        ggplot()
        + geom_hline(yintercept=loss, color=SLATE, linetype="dotted", size=0.5)
        + geom_line(aes("cycle", "loss"), data=curve[curve["cycle"] <= life], color=INK, size=OTHER_WEIGHT)
        + geom_segment(
            aes(x="stop", xend="end", y="loss0", yend="end_loss"),
            data=ends,
            color=colour,
            linetype="dashed",
            size=1.2,
        )
        + geom_point(aes("end", "end_loss"), data=ends, color=colour, shape=21, fill="white", size=1.8, stroke=0.7)
        + geom_point(aes("x", "y"), data=marker, color=INK, shape=23, fill="white", size=3.0, stroke=0.9)
        + label(stops, INK, 0.5, 4.6)
        + label(named, INK, 1.0, 4.6)
        + scale_x_continuous(limits=[0, upto], breaks=[0, 500, 1000, 1500, 2000, 2500])
        + scale_y_continuous(limits=[0, loss + 3.0])
        + labs(x="Cycle", y="Capacity lost (points)")
        + site_theme()
        + canvas(440, 300)
    )
