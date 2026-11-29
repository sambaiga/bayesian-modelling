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
from scipy.stats import norm

from .hierarchy import label, tint
from .theme import BLUE, GREY, INK, ORANGE, SLATE, canvas, columns, site_theme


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


def slope_priors(priors: dict[str, tuple[float, float]], observed: np.ndarray):  # noqa: ANN201
    """The prior densities of the slope, with the correlation of each region in the data as a hollow point.

    Args:
        priors: Mean and standard deviation of each prior, the first being the subject.
        observed: The correlation of each region.

    Returns:
        The figure.
    """
    grid = np.linspace(-1.6, 1.6, 400)
    rows = pd.concat(
        [pd.DataFrame({"x": grid, "y": norm.pdf(grid, *setting), "prior": name}) for name, setting in priors.items()]
    )
    names = list(priors)
    look = {names[0]: BLUE, names[1]: SLATE}
    peak = float(rows["y"].max())
    labels = pd.DataFrame(
        {
            "x": [priors[names[0]][0] + 0.55, -0.95],
            "y": [
                norm.pdf(priors[names[0]][0] + 0.55, *priors[names[0]]) + 0.12 * peak,
                norm.pdf(-0.95, *priors[names[1]]) + 0.12 * peak,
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
        + scale_x_continuous(limits=[-1.6, 1.6], breaks=[-1, 0, 1])
        + labs(x="Slope on the dipole (standard deviations)", y="")
        + theme(axis_line_y=element_blank(), axis_text_y=element_blank(), axis_ticks_y=element_blank())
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


def shrinkage(frame: pd.DataFrame, centre: float):  # noqa: ANN201
    """The slope of each region without pooling (hollow) and with partial pooling (filled), each with its 90% interval.

    Args:
        frame: Rows with ``region``, ``method`` (``"No pooling"`` or ``"Partial pooling"``), ``mean``, ``lower``,
            ``upper``.
        centre: Posterior mean of the common slope, drawn as a dashed line.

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
        + labs(x="Slope (standard deviations)", y="")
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
