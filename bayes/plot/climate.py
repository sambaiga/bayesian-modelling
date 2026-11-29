"""Figures of the seasonal rainfall forecast: gauge coverage, priors, dipole relation, shrinkage, skill and value.

Each function takes tidy frames and returns one Lets-Plot panel at 440 by 300 pixels, in the colours of the site: blue
for the subject, orange for what to notice, slate for references and the weak alternative.
"""

from __future__ import annotations

from lets_plot import (
    aes,
    element_blank,
    element_text,
    facet_wrap,
    geom_abline,
    geom_bar,
    geom_hline,
    geom_line,
    geom_point,
    geom_rect,
    geom_ribbon,
    geom_segment,
    geom_tile,
    geom_vline,
    ggplot,
    guide_legend,
    guides,
    labs,
    position_jitter,
    scale_color_manual,
    scale_fill_gradient,
    scale_linetype_manual,
    scale_size_manual,
    scale_x_continuous,
    scale_y_continuous,
    scale_y_discrete,
    theme,
)
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm

from .hierarchy import label, tint
from .theme import BLUE, GREY, INK, ORANGE, SLATE, canvas, columns, site_theme

ORANGE_TEXT = "#B3471B"  # orange darkened to read as text, as in the concept diagrams


def coverage(table: pd.DataFrame):  # noqa: ANN201
    """Share of the days of each year that each gauge observed, as one strip of years for each gauge.

    Args:
        table: Rows with ``station``, ``year`` and ``share`` between 0 and 1.

    Returns:
        The figure.
    """
    order = list(dict.fromkeys(table["station"]))
    return (
        ggplot(table, aes("year", "station", fill="share"))
        + geom_tile(width=1.0, height=0.72)
        + scale_fill_gradient(low=tint(BLUE, 0.92), high=BLUE, limits=[0, 1])
        + scale_y_discrete(limits=order[::-1])
        + scale_x_continuous(breaks=[1980, 1990, 2000, 2010, 2020])
        + labs(x="Year", y="", fill="Share of days")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_text(size=10))
        + canvas(440, 220)
    )


def totals(frame: pd.DataFrame):  # noqa: ANN201
    """The seasonal totals of each region as one row of hollow points, with the mean marked and the variation written.

    Regions are ordered by their mean, the driest at the top, so that the spread of the drier regions reads first.

    Args:
        frame: Rows with ``region``, ``season`` and ``total`` in millimetres.

    Returns:
        The figure.
    """
    stats = frame.groupby("region")["total"].agg(["mean", "std", "max"])
    stats["cv"] = stats["std"] / stats["mean"]
    order = list(stats.sort_values("mean").index)
    marks = stats.reset_index().assign(row=lambda rows: rows["region"].map({name: i for i, name in enumerate(order)}))
    marks["label"] = [f"CV {value:.2f}" for value in marks["cv"]]
    reach = float(frame["total"].max())
    notes = pd.DataFrame({"x": reach + 40.0, "y": marks["region"], "label": marks["label"]})
    return (
        ggplot(frame, aes("total", "region"))
        + geom_point(
            color=SLATE,
            shape=21,
            fill="white",
            size=2.2,
            stroke=0.8,
            position=position_jitter(width=0.0, height=0.14, seed=7),
        )
        + geom_point(aes("mean", "region"), data=marks, color=BLUE, shape=124, size=9, stroke=2.4, inherit_aes=False)
        + label(notes, SLATE, size=5.0)
        + scale_y_discrete(limits=order)
        + scale_x_continuous(limits=[250, reach + 230.0], breaks=[500, 1000, 1500])
        + labs(x="Seasonal total (mm)", y="")
        + site_theme()
        + canvas(440, 300)
    )


def drivers(table: pd.DataFrame):  # noqa: ANN201
    """The correlation of each region with the dipole and with El Niño, one row for each region.

    Args:
        table: Rows with ``region``, ``dipole`` and ``enso``.

    Returns:
        The figure.
    """
    rows = table.sort_values("dipole", ascending=False).reset_index(drop=True)
    order = list(rows["region"])
    first = rows.iloc[[0]]
    notes = pd.DataFrame(
        {
            "x": [float(first["dipole"].iloc[0]), float(first["enso"].iloc[0])],
            "y": [order[0], order[0]],
            "label": ["Dipole", "El Niño"],
        }
    )
    return (
        ggplot(rows)
        + geom_segment(aes(x="enso", xend="dipole", y="region", yend="region"), color=tint(SLATE, 0.5), size=1.0)
        + geom_point(aes("enso", "region"), color=SLATE, shape=21, fill="white", size=3.4, stroke=1.2)
        + geom_point(aes("dipole", "region"), color=BLUE, size=3.8)
        + label(notes.iloc[[0]].assign(y=""), BLUE, hjust=0.5, size=5.0)
        + label(notes.iloc[[1]].assign(y=""), SLATE, hjust=0.5, size=5.0)
        + scale_y_discrete(limits=order[::-1] + [""])
        + scale_x_continuous(limits=[0.2, 0.7], breaks=[0.3, 0.4, 0.5, 0.6])
        + labs(x="Correlation with the seasonal total", y="")
        + site_theme()
        + canvas(440, 300)
    )


def slope_priors(  # noqa: ANN201
    priors: dict[str, tuple[float, float]],
    observed: np.ndarray,
    limits: tuple[float, float] = (-1.6, 1.6),
    xlabel: str = "Slope on the dipole (standard deviations)",
    anchors: tuple[float, float] | None = None,
):
    """The prior densities of the slope, with the correlation of each region in the data as a hollow point.

    Args:
        priors: Mean and standard deviation of each prior, the first being the subject.
        observed: The value of each region in the data, drawn as hollow points on the axis.
        limits: Range of the horizontal axis.
        xlabel: Title of the horizontal axis.
        anchors: Horizontal position of the label of each prior; by default the first sits right of the peak of the
            subject and the second at ``-0.95``.

    Returns:
        The figure.
    """
    grid = np.linspace(limits[0], limits[1], 400)
    breaks = [-1, 0, 1] if limits == (-1.6, 1.6) else list(np.round(np.linspace(limits[0], limits[1], 5), 2))
    rows = pd.concat(
        [pd.DataFrame({"x": grid, "y": norm.pdf(grid, *setting), "prior": name}) for name, setting in priors.items()]
    )
    names = list(priors)
    look = {names[0]: BLUE, names[1]: SLATE}
    peak = float(rows["y"].max())
    first, second = anchors if anchors is not None else (priors[names[0]][0] + 0.55, -0.95)
    labels = pd.DataFrame(
        {
            "x": [first, second],
            "y": [
                norm.pdf(first, *priors[names[0]]) + 0.12 * peak,
                norm.pdf(second, *priors[names[1]]) + 0.12 * peak,
            ],
            "label": [names[0], names[1]],
        }
    )
    points = pd.DataFrame({"x": np.asarray(observed, dtype=float), "y": 0.0})
    return (
        ggplot(rows, aes("x", "y", color="prior", linetype="prior"))
        + geom_vline(xintercept=0.0, color=SLATE, linetype="dotted", size=0.5)
        + geom_line(size=1.3)
        + geom_point(
            aes("x", "y"), data=points, color=ORANGE, shape=21, fill="white", size=3.2, stroke=1.2, inherit_aes=False
        )
        + label(labels.iloc[[0]], BLUE, size=5.4)
        + label(labels.iloc[[1]], SLATE, size=5.4)
        + scale_color_manual(values=look)
        + scale_linetype_manual(values={names[0]: "solid", names[1]: "dashed"})
        + scale_x_continuous(limits=list(limits), breaks=breaks)
        + labs(x=xlabel, y="")
        + theme(axis_line_y=element_blank(), axis_text_y=element_blank(), axis_ticks_y=element_blank())
        + site_theme()
        + canvas(440, 300)
    )


def posterior(  # noqa: ANN201
    draws: dict[str, np.ndarray],
    prior: tuple[float, float],
    interval: tuple[float, float] | None = None,
    limits: tuple[float, float] = (-0.4, 1.35),
    xlabel: str = "Common slope on the dipole (standard deviations)",
):
    """The common slope before and after the data, with an optional interval from another method below it.

    Three curves are drawn: the prior, a posterior that is the comparison, and the posterior that is the subject. Each
    label sits on the flank of its own curve, so that the figure needs no key.

    Args:
        draws: Posterior draws of the common slope, the subject first and the comparison second.
        prior: Mean and standard deviation of the prior of the slope.
        interval: Lower and upper end of an interval from another method, drawn in orange below the curves, or ``None``.
        limits: Range of the horizontal axis.
        xlabel: Title of the horizontal axis.

    Returns:
        The figure.

    Raises:
        ValueError: If the draws are not those of exactly two models.
    """
    if len(draws) != 2:
        raise ValueError("draws must hold the subject and one comparison")
    subject, plain = list(draws)
    span = limits[1] - limits[0]
    grid = np.linspace(limits[0], limits[1], 400)
    heights = {name: gaussian_kde(values)(grid) for name, values in draws.items()}
    heights["Prior"] = norm.pdf(grid, *prior)
    curves = pd.concat([pd.DataFrame({"x": grid, "y": height, "curve": name}) for name, height in heights.items()])
    peak = float(curves["y"].max())

    def flank(name: str, share: float, right: bool) -> tuple[float, float]:
        """The point of a curve on its right or left flank at a share of its own peak."""
        height = heights[name]
        top = int(np.argmax(height))
        side = np.arange(top, grid.size) if right else np.arange(top, -1, -1)
        reached = side[height[side] <= share * height[top]]
        index = int(reached[0]) if reached.size else int(side[-1])
        return float(grid[index]), float(height[index])

    left_first = float(grid[int(np.argmax(heights[subject]))]) < float(grid[int(np.argmax(heights[plain]))])
    points = {
        subject: flank(subject, 0.45, not left_first),  # the subject takes the side that the comparison does not
        plain: flank(plain, 0.8, left_first),
        "Prior": flank("Prior", 0.7, False),
    }
    leftwards = {subject: left_first, plain: not left_first, "Prior": True}
    notes = pd.DataFrame(
        {
            "x": [points[name][0] + (-0.02 if leftwards[name] else 0.02) * span for name in points],
            "y": [points[name][1] + 0.04 * peak for name in points],
            "label": list(points),
        }
    )
    look = {subject: BLUE, plain: BLUE, "Prior": SLATE}
    dash = {subject: "solid", plain: "dashed", "Prior": "dotted"}
    plot = ggplot(curves, aes("x", "y", color="curve", linetype="curve", size="curve")) + geom_line()
    if interval is not None:
        bracket = pd.DataFrame({"lower": [interval[0]], "upper": [interval[1]], "y": [-0.09 * peak]})
        middle = pd.DataFrame(
            {"x": [(interval[0] + interval[1]) / 2], "y": [-0.2 * peak], "label": ["Resampled seasons"]}
        )
        plot += geom_segment(
            aes(x="lower", xend="upper", y="y", yend="y"), data=bracket, color=ORANGE, size=1.6, inherit_aes=False
        )
        plot += label(middle, ORANGE_TEXT, hjust=0.5, size=5.0)
    for index, name in enumerate(points):
        plot += label(
            notes.iloc[[index]], SLATE if name == "Prior" else BLUE, hjust=1.0 if leftwards[name] else 0.0, size=5.0
        )
    return (
        plot
        + scale_color_manual(values=look)
        + scale_linetype_manual(values=dash)
        + scale_size_manual(values={subject: 1.6, plain: 1.0, "Prior": 0.9})
        + scale_x_continuous(limits=list(limits))
        + labs(x=xlabel, y="")
        + theme(axis_line_y=element_blank(), axis_text_y=element_blank(), axis_ticks_y=element_blank())
        + site_theme()
        + canvas(440, 300)
    )


def fan(frame: pd.DataFrame, region: str):  # noqa: ANN201
    """Held-out forecasts of one region: the 90% band and median of the model, the band of climatology, the outcomes.

    Args:
        frame: Rows with ``season``, ``median``, ``lower``, ``upper``, ``observed``, ``reference_lower`` and
            ``reference_upper``, one for each held-out season of the region.
        region: Name of the region, written in the label of the band.

    Returns:
        The figure.
    """
    outside = frame[(frame["observed"] < frame["lower"]) | (frame["observed"] > frame["upper"])]
    inside = frame.drop(outside.index)
    first = frame["season"].min()
    notes = pd.DataFrame(
        {
            "x": [first, first],
            "y": [float(frame["upper"].max()) + 0.55, float(frame["reference_upper"].max()) + 0.15],
            "label": [f"Forecast, 90% band ({region})", "Climatology"],
        }
    )
    plot = (
        ggplot(frame)
        + geom_ribbon(aes(x="season", ymin="lower", ymax="upper"), fill=tint(BLUE, 0.82), color="rgba(0,0,0,0)")
        + geom_line(aes("season", "reference_lower"), color=SLATE, linetype="dashed", size=0.7)
        + geom_line(aes("season", "reference_upper"), color=SLATE, linetype="dashed", size=0.7)
        + geom_line(aes("season", "median"), color=BLUE, size=1.6)
        + geom_point(aes("season", "observed"), data=inside, color=SLATE, shape=21, fill="white", size=2.6, stroke=1.0)
    )
    if len(outside):
        plot += geom_point(
            aes("season", "observed"), data=outside, color=ORANGE, shape=21, fill="white", size=3.2, stroke=1.4
        )
    return (
        plot
        + label(notes.iloc[[0]], BLUE, size=5.0)
        + label(notes.iloc[[1]], SLATE, size=5.0)
        + scale_x_continuous(breaks=[1985, 1995, 2005, 2015, 2025], labels=["1985", "1995", "2005", "2015", "2025"])
        + labs(x="Season (starting year)", y="Standardised total")
        + site_theme()
        + canvas(440, 300)
    )


def relation(points: pd.DataFrame, line: pd.DataFrame):  # noqa: ANN201
    """The seasonal total against the dipole for each region, with the fitted line of the partially pooled model.

    Args:
        points: Rows with ``region``, ``x`` and ``y``, both standardised.
        line: Rows with ``region``, ``x`` and ``y`` of the posterior mean line.

    Returns:
        The figure.
    """
    return (
        ggplot()
        + geom_hline(yintercept=0.0, color=GREY, size=0.5)
        + geom_vline(xintercept=0.0, color=GREY, size=0.5)
        + geom_point(aes("x", "y"), data=points, color=INK, shape=21, fill="white", size=1.6, stroke=0.6)
        + geom_line(aes("x", "y"), data=line, color=BLUE, size=1.3)
        + facet_wrap("region", ncol=columns(3, 2))
        + labs(x="Dipole index (standard deviations)", y="Seasonal total (standard deviations)")
        + site_theme()
        + canvas(660, 380, 6, 3, 2)
    )


def shrinkage(frame: pd.DataFrame, centre: float, xlabel: str = "Slope (standard deviations)"):  # noqa: ANN201
    """The slope of each region without pooling (hollow) and with partial pooling (filled), each with its 90% interval.

    Args:
        frame: Rows with ``region``, ``method`` (``"No pooling"`` or ``"Partial pooling"``), ``mean``, ``lower``,
            ``upper``.
        centre: Posterior mean of the common slope, drawn as a dashed line.
        xlabel: Title of the horizontal axis.

    Returns:
        The figure.
    """
    order = list(frame.loc[frame["method"] == "Partial pooling"].sort_values("mean")["region"])
    shifted = frame.assign(shift=np.where(frame["method"] == "Partial pooling", 0.17, -0.17))
    shifted["row"] = shifted["region"].map({name: index for index, name in enumerate(order)}) + shifted["shift"]
    none, partial = shifted[shifted["method"] == "No pooling"], shifted[shifted["method"] == "Partial pooling"]
    names = pd.DataFrame({"x": [centre], "y": [len(order) - 0.35], "label": ["Common slope"]})
    return (
        ggplot()
        + geom_vline(xintercept=centre, color=SLATE, linetype="dashed", size=0.6)
        + geom_segment(aes(x="lower", xend="upper", y="row", yend="row"), data=none, color=SLATE, size=0.9)
        + geom_point(aes("mean", "row"), data=none, color=SLATE, shape=21, fill="white", size=3.2, stroke=1.0)
        + geom_segment(aes(x="lower", xend="upper", y="row", yend="row"), data=partial, color=BLUE, size=1.3)
        + geom_point(aes("mean", "row"), data=partial, color=BLUE, size=3.4)
        + label(names, SLATE, hjust=0.5, size=5.0)
        + scale_y_continuous(breaks=list(range(len(order))), labels=order, limits=[-0.6, len(order) - 0.1])
        + labs(x=xlabel, y="")
        + site_theme()
        + canvas(440, 300)
    )


def skill(table: pd.DataFrame, reference: str, title: str):  # noqa: ANN201
    """The skill of each method against climatology, with a 90% interval over seasons.

    Args:
        table: Rows with ``method``, ``skill``, ``lower`` and ``upper``, best first.
        reference: Name of the reference, drawn as the zero line.
        title: Axis title that names the score.

    Returns:
        The figure.
    """
    rows = table.assign(tone=np.where(table["skill"] < 0, "worse", "better"))
    rows["row"] = np.arange(len(rows))[::-1]
    subject = rows.iloc[[0]]
    others = rows.iloc[1:]
    zero = pd.DataFrame({"x": [0.0], "y": [len(rows) - 0.35], "label": [reference]})
    plot = ggplot() + geom_vline(xintercept=0.0, color=SLATE, size=0.8)
    for part, colour, weight in ((others, SLATE, 0.9), (subject, BLUE, 1.4)):
        plot += geom_segment(aes(x="lower", xend="upper", y="row", yend="row"), data=part, color=colour, size=weight)
        plot += geom_point(aes("skill", "row"), data=part, color=colour, size=3.4)
    worse = rows[rows["skill"] < 0]
    if len(worse):
        plot += geom_point(aes("skill", "row"), data=worse, color=ORANGE, size=3.8)
    return (
        plot
        + label(zero, SLATE, hjust=0.5, size=5.0)
        + scale_y_continuous(breaks=list(rows["row"]), labels=list(rows["method"]), limits=[-0.6, len(rows) - 0.1])
        + labs(x=title, y="")
        + site_theme()
        + canvas(440, 300)
    )


def value(frame: pd.DataFrame, subject: str, band: pd.DataFrame | None = None):  # noqa: ANN201
    """The relative economic value of each forecast against the cost-loss ratio, with a one-row key below the axis.

    Args:
        frame: Rows with ``method``, ``ratio`` and ``value``.
        subject: The method drawn heavy and in blue.
        band: Rows with ``ratio``, ``lower`` and ``upper`` of an interval for the subject, drawn as a pale band.

    Returns:
        The figure.

    Raises:
        ValueError: If more than two other methods are drawn, since colour does not identify them reliably.
    """
    names = list(dict.fromkeys(frame["method"]))
    others = [name for name in names if name != subject]
    if len(others) > 2:
        raise ValueError("colour identifies at most three lines here: the subject and two others")
    colours = {subject: BLUE, **dict(zip(others, [SLATE, tint(SLATE, 0.2)], strict=False))}
    dashes = {subject: "solid", **{name: ("dashed" if index else "solid") for index, name in enumerate(others)}}
    plot = ggplot(frame, aes("ratio", "value", color="method", linetype="method", size="method"))
    if band is not None:
        plot += geom_ribbon(
            aes(x="ratio", ymin="lower", ymax="upper"),
            data=band,
            fill=tint(BLUE, 0.85),
            color="rgba(0,0,0,0)",
            inherit_aes=False,
        )
    return (
        plot
        + geom_hline(yintercept=0.0, color=SLATE, linetype="dotted", size=0.5)
        + geom_line()
        + scale_color_manual(values=colours)
        + scale_linetype_manual(values=dashes)
        + scale_size_manual_for(subject, others)
        + scale_x_continuous(limits=[0.05, 0.9], breaks=[0.2, 0.4, 0.6, 0.8])
        + labs(x="Cost-loss ratio of acting", y="Relative economic value")
        + site_theme()
        + guides(color=guide_legend(nrow=1), linetype=guide_legend(nrow=1), size=guide_legend(nrow=1))
        + theme(legend_position="bottom", legend_title=element_blank())
        + canvas(440, 300)
    )


def scale_size_manual_for(subject: str, others: list[str]):  # noqa: ANN201
    """Line weights that make the subject heavy and the others thin."""
    return scale_size_manual(values={subject: 1.6, **dict.fromkeys(others, 1.0)})


def pit(histogram: pd.DataFrame, bins: int = 10):  # noqa: ANN201
    """Histogram of the probability integral transform, with the share of a calibrated forecast as a dashed line.

    Args:
        histogram: Rows with ``centre`` and ``share``, from ``bayes.climate.checks.pit_histogram``.
        bins: Number of intervals, which sets the calibrated share ``1 / bins``.

    Returns:
        The figure.
    """
    return (
        ggplot(histogram, aes("centre", "share"))
        + geom_bar(stat="identity", width=0.9, fill=tint(BLUE, 0.55), color=BLUE, size=0.4)
        + geom_hline(yintercept=1.0 / bins, color=SLATE, linetype="dashed", size=0.7)
        + scale_x_continuous(limits=[0, 1], breaks=[0, 0.5, 1])
        + scale_y_continuous(limits=[0, float(max(histogram["share"].max(), 1.0 / bins) * 1.15)])
        + labs(x="Probability integral transform", y="Share of forecasts")
        + site_theme()
        + canvas(440, 300)
    )


def reliability(points: pd.DataFrame, rate: float):  # noqa: ANN201
    """Observed frequency against forecast probability in bins, with the diagonal and the base rate.

    Args:
        points: Rows with ``forecast``, ``observed`` and ``count``.
        rate: The frequency of the event in the sample, drawn as a dotted line.

    Returns:
        The figure.
    """
    names = pd.DataFrame({"x": [0.9, 0.62], "y": [0.84, rate + 0.04], "label": ["Reliable", "Base rate"]})
    return (
        ggplot()
        + geom_abline(slope=1.0, intercept=0.0, color=SLATE, linetype="dashed", size=0.7)
        + geom_hline(yintercept=rate, color=GREY, linetype="dotted", size=0.7)
        + geom_line(aes("forecast", "observed"), data=points, color=BLUE, size=1.3)
        + geom_point(
            aes("forecast", "observed", size="count"), data=points, color=BLUE, shape=21, fill="white", stroke=1.1
        )
        + label(names, SLATE, hjust=0.5, size=5.0)
        + scale_x_continuous(limits=[0, 1], breaks=[0, 0.5, 1])
        + scale_y_continuous(limits=[0, 1], breaks=[0, 0.5, 1])
        + theme(legend_position="none")
        + labs(x="Forecast probability of a dry season", y="Observed frequency")
        + site_theme()
        + canvas(440, 300)
    )


def gain(frame: pd.DataFrame, threshold: float):  # noqa: ANN201
    """The gain in CRPS of the model over climatology in each season against the dipole index of that season.

    Args:
        frame: Rows with ``dmi`` and ``gain`` (climatology minus model; positive favours the model).
        threshold: The absolute index above which a season counts as strong; both sides are shaded.

    Returns:
        The figure.
    """
    low, high = float(frame["dmi"].min()) - 0.1, float(frame["dmi"].max()) + 0.1
    top = float(frame["gain"].max()) * 1.1
    bottom = float(frame["gain"].min()) * 1.1
    bands = pd.DataFrame(
        {"xmin": [low, threshold], "xmax": [-threshold, high], "ymin": [bottom] * 2, "ymax": [top] * 2}
    )
    worse = frame[frame["gain"] < 0]
    better = frame[frame["gain"] >= 0]
    plot = (
        ggplot()
        + geom_rect(
            aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax"),
            data=bands,
            fill=tint(SLATE, 0.88),
            color="rgba(0,0,0,0)",
        )
        + geom_hline(yintercept=0.0, color=SLATE, size=0.8)
        + geom_point(aes("dmi", "gain"), data=better, color=BLUE, shape=21, fill="white", size=2.8, stroke=1.2)
    )
    if len(worse):
        plot += geom_point(aes("dmi", "gain"), data=worse, color=ORANGE, shape=21, fill="white", size=2.8, stroke=1.2)
    note = pd.DataFrame({"x": [low + 0.03], "y": [top * 0.92], "label": ["Strong dipole"]})
    return (
        plot
        + label(note, SLATE, size=5.0)
        + scale_x_continuous(limits=[low, high])
        + labs(x="Dipole index of the season", y="Gain in CRPS over climatology")
        + site_theme()
        + canvas(440, 300)
    )
