"""Figures of the Beta regression post: the likelihood, the curve, the priors and what the data taught the model.

Every function takes tidy arrays or frames and returns a Lets-Plot figure at the size of the series, 440 by 300, with
the colours of the site: blue for the subject, slate for the rest and orange for the one thing to notice. Densities of
the priors are exact, from SciPy, so no sampling is involved; densities of posterior draws are kernel estimates.
"""

from __future__ import annotations

from lets_plot import (
    aes,
    element_text,
    geom_hline,
    geom_line,
    geom_point,
    geom_ribbon,
    geom_segment,
    geom_vline,
    ggplot,
    labs,
    scale_color_manual,
    scale_linetype_manual,
    scale_x_continuous,
    scale_y_continuous,
    scale_y_discrete,
    theme,
)
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from .hierarchy import label, spread, tint
from .theme import BLUE, INK, ORANGE, SLATE, canvas, site_theme


def _named(densities: dict[str, np.ndarray], grid: np.ndarray, subject: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long frame of the curves and the frame of their direct labels, placed on the curves' peaks without overlap."""
    names = list(densities)
    frame = pd.concat(
        [pd.DataFrame({"x": grid, "density": values, "curve": name}) for name, values in densities.items()],
        ignore_index=True,
    )
    tops = frame.loc[frame.groupby("curve")["density"].idxmax()].set_index("curve")
    edge = float(grid.max() - grid.min())
    ceiling = float(tops["density"].max())
    ys = spread([float(tops.loc[name, "density"]) + 0.07 * ceiling for name in names], 0.10 * ceiling)
    xs = [
        float(tops.loc[name, "x"]) + 0.03 * edge
        if tops.loc[name, "x"] > grid.min() + 0.06 * edge
        else float(grid.min()) + 0.35 * edge
        for name in names
    ]
    ys = [
        y if tops.loc[name, "x"] > grid.min() + 0.06 * edge else float(tops.loc[name, "density"]) + 0.10 * ceiling
        for name, y in zip(names, ys, strict=True)
    ]
    marks = pd.DataFrame({"x": xs, "y": ys, "label": names})
    return frame, marks


def densities_figure(  # noqa: ANN201
    densities: dict[str, np.ndarray], grid: np.ndarray, subject: str, xlabel: str, width: int = 440
):
    """Several exact densities on one axis, the one the post chose in blue and the others in slate, labelled directly.

    Args:
        densities: Density on ``grid`` for each name; the names are printed beside the curves.
        grid: Values at which the densities are given.
        subject: Name of the curve that the post chose; the last name is drawn dashed.
        xlabel: Label of the horizontal axis.
        width: Width of the canvas in pixels.

    Returns:
        The figure.

    Raises:
        ValueError: If ``subject`` is not one of the densities.
    """
    if subject not in densities:
        raise ValueError("the subject must be one of the densities")
    names = list(densities)
    frame, marks = _named(densities, np.asarray(grid, dtype=float), subject)
    colours = {name: BLUE if name == subject else SLATE for name in names}
    dashes = {name: "solid" if index < len(names) - 1 else "dashed" for index, name in enumerate(names)}
    return (
        ggplot(frame, aes("x", "density", color="curve"))
        + geom_line(aes(linetype="curve"), size=1.3)
        + scale_color_manual(values=colours)
        + scale_linetype_manual(values=dashes)
        + label(marks, INK, size=5.2)
        + scale_x_continuous(limits=[float(np.min(grid)), float(np.max(grid)) + 0.28 * float(np.ptp(grid))])
        + labs(x=xlabel, y="Density")
        + site_theme()
        + canvas(width, 300)
    )


def beta_shapes(means: list[float], precision: float, grid: np.ndarray | None = None):  # noqa: ANN201
    """Beta densities with different means and one precision, to show why the likelihood respects the unit interval.

    Args:
        means: Means of the densities, between 0 and 1; the second is drawn in blue.
        precision: Precision ``phi``, so that the shapes are ``mean * phi`` and ``(1 - mean) * phi``.
        grid: Values in (0, 1) at which to draw.

    Returns:
        The figure.

    Raises:
        ValueError: If a mean is outside (0, 1) or the precision is not positive.
    """
    if precision <= 0 or any(not 0.0 < m < 1.0 for m in means):
        raise ValueError("the means must lie in (0, 1) and the precision must be positive")
    axis = np.linspace(0.005, 0.995, 400) if grid is None else grid
    densities = {f"Mean {m:.2f}": stats.beta.pdf(axis, m * precision, (1 - m) * precision) for m in means}
    return densities_figure(
        densities, axis, f"Mean {means[1]:.2f}" if len(means) > 1 else f"Mean {means[0]:.2f}", "Scaled state of health"
    )


def logit_link(span: float = 6.0):  # noqa: ANN201
    """The inverse logit, which turns any linear predictor into a mean between zero and one.

    Args:
        span: The linear predictor is drawn from ``-span`` to ``span``.

    Returns:
        The figure, with the range of the predictor of a healthy cell marked.
    """
    eta = np.linspace(-span, span, 300)
    curve = pd.DataFrame({"eta": eta, "mean": expit(eta)})
    marks = pd.DataFrame({"x": [0.2], "y": [0.97], "label": ["Mean stays below 1"]})
    return (
        ggplot(curve, aes("eta", "mean"))
        + geom_hline(yintercept=1.0, color=SLATE, linetype="dotted", size=0.5)
        + geom_hline(yintercept=0.0, color=SLATE, linetype="dotted", size=0.5)
        + geom_line(color=BLUE, size=1.5)
        + label(marks.assign(y=1.05), SLATE, size=5.2)
        + label(pd.DataFrame({"x": [-span + 0.2], "y": [0.06], "label": ["Mean stays above 0"]}), SLATE, size=5.2)
        + scale_y_continuous(limits=[-0.02, 1.1], breaks=[0, 0.5, 1])
        + labs(x="Linear predictor (logit scale)", y="Mean of the Beta")
        + site_theme()
        + canvas(440, 300)
    )


def curve_parts(alpha: float, amplitude: float, rate: float, ceiling: float = 1.1, span: float = 1.4):  # noqa: ANN201
    """The mean curve of the model and the saturating term that bends it, against cycle in thousands.

    Args:
        alpha: Initial level on the logit scale.
        amplitude: Amplitude of the saturating decay, on the logit scale.
        rate: Rate of the decay per thousand cycles.
        ceiling: Divisor of the state of health, so that the curve is drawn in percent.
        span: Longest cycle drawn, in thousands.

    Returns:
        The figure: the state of health in percent with its starting level and its floor marked.
    """
    cycle = np.linspace(0.0, span, 300)
    eta = alpha - amplitude * (1.0 - np.exp(-rate * cycle))
    soh = 100.0 * ceiling * expit(eta)
    start, floor = 100.0 * ceiling * expit(alpha), 100.0 * ceiling * expit(alpha - amplitude)
    frame = pd.DataFrame({"cycle": cycle * 1000.0, "soh": soh})
    notes = pd.DataFrame(
        {
            "x": [20.0, span * 1000.0 * 0.6],
            "y": [start + 3.0, floor - 4.0],
            "label": [f"Starts at {start:.0f}%", f"Settles towards {floor:.0f}%"],
        }
    )
    return (
        ggplot(frame, aes("cycle", "soh"))
        + geom_hline(yintercept=start, color=SLATE, linetype="dotted", size=0.5)
        + geom_hline(yintercept=floor, color=SLATE, linetype="dotted", size=0.5)
        + geom_line(color=BLUE, size=1.5)
        + label(notes, INK, size=5.2)
        + scale_y_continuous(limits=[floor - 10.0, start + 8.0])
        + labs(x="Cycle", y="State of health (%)")
        + site_theme()
        + canvas(440, 300)
    )


def prior_posterior(grid: np.ndarray, prior: np.ndarray, draws: np.ndarray, xlabel: str):  # noqa: ANN201
    """Exact prior density against the density of the posterior draws of one parameter, with the 90% interval shaded.

    Args:
        grid: Values at which the prior density is given.
        prior: Prior density on ``grid``.
        draws: Posterior draws of the parameter.
        xlabel: Label of the horizontal axis.

    Returns:
        The figure: the prior in slate, the posterior in blue with its interval shaded, labelled directly.
    """
    posterior = stats.gaussian_kde(np.asarray(draws, dtype=float), bw_method="silverman")(grid)
    low, high = np.quantile(draws, [0.05, 0.95])
    frame = pd.concat(
        [
            pd.DataFrame({"x": grid, "density": prior, "curve": "Prior"}),
            pd.DataFrame({"x": grid, "density": posterior, "curve": "Posterior"}),
        ],
        ignore_index=True,
    )
    band = pd.DataFrame({"x": grid, "density": posterior})
    band = band[(band["x"] >= low) & (band["x"] <= high)].assign(zero=0.0)
    top = max(float(np.max(prior)), float(posterior.max()))
    peak_x = float(grid[int(np.argmax(posterior))])
    edge = float(grid.max() - grid.min())
    return (
        ggplot(frame, aes("x", "density", color="curve"))
        + geom_ribbon(
            aes(x="x", ymin="zero", ymax="density"), data=band, fill=tint(BLUE, 0.75), size=0, inherit_aes=False
        )
        + geom_line(size=1.3)
        + scale_color_manual(values={"Prior": SLATE, "Posterior": BLUE})
        + label(
            pd.DataFrame(
                {"x": [peak_x + 0.04 * edge], "y": [min(top, posterior.max()) * 0.98], "label": ["Posterior"]}
            ),
            BLUE,
            size=5.4,
        )
        + label(
            pd.DataFrame(
                {
                    "x": [float(grid[int(np.argmax(prior))]) + 0.04 * edge],
                    "y": [float(np.max(prior)) * 0.98],
                    "label": ["Prior"],
                }
            ),
            SLATE,
            size=5.4,
        )
        + scale_x_continuous(limits=[float(grid.min()), float(grid.max())])
        + labs(x=xlabel, y="Density")
        + site_theme()
        + canvas(440, 300)
    )


def predictive_densities(observed: np.ndarray, prior: np.ndarray, posterior: np.ndarray):  # noqa: ANN201
    """Density of the observed state of health with the prior and the posterior predictive densities.

    Args:
        observed: Observed values in percent.
        prior: Prior predictive draws in percent.
        posterior: Posterior predictive draws in percent.

    Returns:
        The figure: the observed density in blue, the posterior predictive dashed in slate, the prior predictive in
        orange, because the prior's excess at the top is what the figure is to show.
    """
    grid = np.linspace(0.0, 115.0, 300)
    densities = {
        name: stats.gaussian_kde(np.asarray(values, dtype=float), bw_method="silverman")(grid)
        for name, values in (("Observed", observed), ("Prior predictive", prior), ("Posterior predictive", posterior))
    }
    frame, marks = _named(densities, grid, "Observed")
    frame = frame.rename(columns={"x": "soh"})
    top = float(densities["Observed"].max())
    marks = marks.assign(
        x=[96.0, 112.0, 40.0],
        y=[top * 1.03, float(densities["Prior predictive"].max()) * 0.86, top * 0.36],
    )
    return (
        ggplot(frame, aes("soh", "density", color="curve"))
        + geom_line(aes(linetype="curve"), size=1.3)
        + scale_color_manual(values={"Observed": BLUE, "Prior predictive": ORANGE, "Posterior predictive": SLATE})
        + scale_linetype_manual(
            values={"Observed": "solid", "Prior predictive": "solid", "Posterior predictive": "dashed"}
        )
        + label(marks.iloc[[0]], BLUE, hjust=1.0, size=5.4)
        + label(marks.iloc[[1]], "#B3471B", hjust=0.0, size=5.4)
        + label(marks.iloc[[2]], SLATE, hjust=0.0, size=5.4)
        + scale_x_continuous(limits=[0, 140], breaks=[0, 25, 50, 75, 100])
        + labs(x="State of health (%)", y="Density")
        + site_theme()
        + canvas(440, 300)
    )


def score_dumbbell(scores: pd.DataFrame, measure: str, title: str, reference: float | None = None):  # noqa: ANN201
    """One score for each held-out cell with and without the diagnostics, joined by a line.

    Args:
        scores: Rows with ``cell``, ``strategy`` (``complete`` with, ``control`` without) and the column ``measure``.
        measure: Name of the score column.
        title: Label of the horizontal axis.
        reference: Value drawn as a dotted vertical reference, such as the nominal coverage.

    Returns:
        The figure: a filled blue point with the diagnostics, a hollow slate point without.
    """
    wide = scores.pivot(index="cell", columns="strategy", values=measure).reset_index()
    cells = list(wide["cell"])
    long = scores.assign(kind=scores["strategy"].map({"complete": "With", "control": "Without"}))
    figure = ggplot(long, aes(y="cell"))
    if reference is not None:
        figure = figure + geom_vline(xintercept=reference, color=SLATE, linetype="dotted", size=0.6)
    return (
        figure
        + geom_segment(aes(x="control", xend="complete", yend="cell"), data=wide, color=tint(SLATE, 0.3), size=1.2)
        + geom_point(
            aes(x=measure),
            data=long[long["kind"] == "Without"],
            shape=21,
            fill="white",
            color=SLATE,
            size=3.6,
            stroke=1.4,
        )
        + geom_point(aes(x=measure), data=long[long["kind"] == "With"], shape=16, color=BLUE, size=3.6)
        + scale_y_discrete(limits=cells[::-1])
        + labs(x=title, y="")
        + site_theme()
        + theme(axis_text_y=element_text(size=11))
        + canvas(440, 300)
    )


def accuracy_coverage(scores: pd.DataFrame, nominal: float = 0.9, tolerance: float = 0.1):  # noqa: ANN201
    """Error of the median against coverage of the interval for each held-out cell, to show that the two differ.

    Args:
        scores: Rows with ``cell``, ``mae`` and ``coverage`` of one strategy.
        nominal: Nominal coverage of the interval, drawn as a dotted reference.
        tolerance: A coverage more than this below ``nominal`` is drawn in orange.

    Returns:
        The figure: one labelled point for each cell.
    """
    frame = scores.assign(
        kind=np.where(scores["coverage"] < nominal - tolerance, "Under", "Near"),
    )
    under = frame[frame["kind"] == "Under"]
    near = frame[frame["kind"] == "Near"]
    names = under.assign(x=under["mae"] + 0.03 * float(frame["mae"].max()), y=under["coverage"], label=under["cell"])
    if len(near):  # the cells that are close together share one label, so that no text overlaps
        text = near["cell"].iloc[0] if len(near) == 1 else f"{near['cell'].min()} to {near['cell'].max()}"
        group = pd.DataFrame(
            {
                "x": [float(near["mae"].max()) + 0.05 * float(frame["mae"].max())],
                "y": [float(near["coverage"].mean()) + 0.07],
                "label": [text],
            }
        )
        names = pd.concat([names, group], ignore_index=True)
    return (
        ggplot(frame, aes("mae", "coverage", color="kind"))
        + geom_hline(yintercept=nominal, color=SLATE, linetype="dotted", size=0.6)
        + geom_point(shape=21, fill="white", size=4.2, stroke=1.6)
        + scale_color_manual(values={"Near": BLUE, "Under": ORANGE})
        + label(names, INK, size=5.0)
        + scale_y_continuous(limits=[0, 1.05])
        + scale_x_continuous(limits=[0, float(frame["mae"].max()) * 1.35])
        + labs(x="Error of the median (points of state of health)", y="Coverage of the 90% interval")
        + site_theme()
        + canvas(440, 300)
    )


def feature_panel(frame: pd.DataFrame, column: str, name: str):  # noqa: ANN201
    """One diagnostic of one cell against the cycle, with hollow points.

    Args:
        frame: Rows of one cell with ``cycle`` and the column ``column``.
        column: Name of the diagnostic column.
        name: Label of the vertical axis.

    Returns:
        The figure.
    """
    return (
        ggplot(frame, aes("cycle", column))
        + geom_point(color=BLUE, shape=21, fill="white", size=1.8, stroke=0.9)
        + labs(x="Cycle", y=name)
        + site_theme()
        + canvas(440, 300)
    )


def bands_per_cell(frame: pd.DataFrame, cell: str):  # noqa: ANN201
    """Median, 90% band and observed state of health of one held-out cell.

    Args:
        frame: Rows with ``cell``, ``cycle``, ``observed``, ``median``, ``lower`` and ``upper``.
        cell: The cell to draw.

    Returns:
        The figure.

    Raises:
        ValueError: If the cell is not in the frame.
    """
    rows = frame[frame["cell"] == cell]
    if rows.empty:
        raise ValueError(f"no rows for cell {cell!r}")
    return (
        ggplot(rows, aes("cycle"))
        + geom_hline(yintercept=80.0, color=SLATE, linetype="dotted", size=0.5)
        + geom_ribbon(aes(ymin="lower", ymax="upper"), fill=tint(BLUE, 0.8), size=0)
        + geom_line(aes(y="median"), color=BLUE, size=1.3)
        + geom_point(aes(y="observed"), color=INK, shape=21, fill="white", size=1.6, stroke=0.8)
        + label(pd.DataFrame({"x": [float(rows["cycle"].min()) + 15.0], "y": [8.0], "label": [cell]}), INK, size=5.6)
        + scale_y_continuous(limits=[0, 112])
        + labs(x="Cycle", y="State of health (%)")
        + site_theme()
        + canvas(440, 300)
    )
