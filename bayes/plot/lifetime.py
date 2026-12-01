"""Figures of the machine-lifetime study: one message each, direct labels and the colours of the blog.

Every function takes tidy data frames and returns a Lets-Plot figure; none fits a model. The quantities that feed them
come from ``bayes.lifetime``.
"""

from __future__ import annotations

from lets_plot import (
    aes,
    element_text,
    geom_area_ridges,
    geom_bar,
    geom_density,
    geom_hline,
    geom_line,
    geom_lollipop,
    geom_point,
    geom_ribbon,
    geom_segment,
    geom_text,
    geom_vline,
    ggmarginal,
    ggplot,
    labs,
    scale_color_manual,
    scale_fill_manual,
    scale_linetype_manual,
    scale_shape_manual,
    scale_x_continuous,
    scale_x_log10,
    scale_y_continuous,
    scale_y_discrete,
    scale_y_log10,
    theme,
)
import numpy as np
import pandas as pd
from scipy import stats

from .hierarchy import label, spread, tint
from .theme import BLUE, INK, ORANGE, SITE_FONT, SLATE, canvas, site_theme

ORANGE_TEXT = "#B3471B"  # orange darkened to read as text


def rates(grid: np.ndarray, prior: np.ndarray, likelihood: np.ndarray, posterior: np.ndarray):  # noqa: ANN201
    """Prior, likelihood and posterior density of the failure rate on one grid.

    Args:
        grid: Failure rates, per machine-year.
        prior: Prior density on the grid.
        likelihood: Likelihood on the grid, scaled to the height of the posterior so that it can share the axis.
        posterior: Posterior density on the grid.

    Returns:
        The figure.
    """
    frame = pd.DataFrame(
        {
            "rate": np.tile(grid, 3),
            "density": np.concatenate([prior, likelihood, posterior]),
            "curve": np.repeat(["Prior", "Likelihood", "Posterior"], len(grid)),
        }
    )
    colours = {"Prior": SLATE, "Likelihood": SLATE, "Posterior": BLUE}
    tops = frame.loc[frame.groupby("curve")["density"].idxmax()].set_index("curve")
    step = 0.03 * float(grid.max())
    placed = {"Prior": (-step, 1.0), "Posterior": (step, 0.0), "Likelihood": (0.0, 0.5)}
    names = [
        label(
            pd.DataFrame(
                {"x": [tops.loc[curve, "rate"] + shift], "y": [tops.loc[curve, "density"] * 1.03], "label": [curve]}
            ),
            INK,
            hjust=hjust,
            size=5.4,
        )
        for curve, (shift, hjust) in placed.items()
    ]
    return (
        ggplot(frame, aes("rate", "density", color="curve"))
        + geom_line(aes(linetype="curve"), size=1.3)
        + scale_color_manual(values=colours)
        + scale_linetype_manual(values={"Prior": "solid", "Likelihood": "dashed", "Posterior": "solid"})
        + names[0]
        + names[1]
        + names[2]
        + labs(x="Failure rate (per machine-year)", y="Density")
        + site_theme()
        + canvas(440, 300)
    )


def prior_check(shares: np.ndarray, observed: int, source: str = "prior"):  # noqa: ANN201
    """Predictive share of each number of failures in a pilot, with the observed count highlighted.

    The same figure serves the prior predictive check (pilots simulated before the data) and the posterior predictive
    check (repeat pilots simulated after them).

    Args:
        shares: Share of predictive draws for each count, from zero upwards.
        observed: The number of failures in the pilot.
        source: ``"prior"`` or ``"posterior"``, which names the draws on the vertical axis.

    Returns:
        The figure.
    """
    frame = pd.DataFrame(
        {
            "failures": np.arange(len(shares)),
            "share": shares,
            "kind": np.where(np.arange(len(shares)) == observed, "Observed", "Other"),
        }
    )
    pointer = pd.DataFrame(
        {"x": [float(observed)], "y": [float(shares[observed]) + 0.06], "label": [f"Observed: {observed}"]}
    )
    return (
        ggplot(frame, aes(x="failures", y="share", color="kind"))
        + geom_lollipop(size=1.6, fatten=3.2)
        + scale_color_manual(values={"Observed": ORANGE, "Other": SLATE})
        + label(pointer, INK, hjust=0.5, size=5.4)
        + scale_x_continuous(breaks=list(range(len(shares))))
        + scale_y_continuous(limits=[-0.025, float(shares.max()) * 1.1])
        + labs(x="Failures in the pilot", y=f"Share of {source} predictive draws")
        + site_theme()
        + canvas(440, 300)
    )


def traces(draws: np.ndarray, ylabel: str = "Failure rate (per machine-year)"):  # noqa: ANN201
    """The draws of each chain against the iteration, with the marginal density of all draws at the right.

    Args:
        draws: Array of shape (chains, draws).
        ylabel: Label of the vertical axis.

    Returns:
        The figure: one line for each chain, all in blue because the point is that they cannot be told apart.
    """
    chains, length = draws.shape
    frame = pd.DataFrame(
        {
            "iteration": np.tile(np.arange(length), chains),
            "rate": draws.ravel(),
            "chain": np.repeat([f"Chain {index + 1}" for index in range(chains)], length),
        }
    )
    return (
        ggplot(frame, aes("iteration", "rate"))
        + geom_line(aes(group="chain"), color=BLUE, size=0.5, alpha=0.7)
        + ggmarginal("r", size=0.22, layer=geom_density(color=BLUE, fill=tint(BLUE, 0.75), size=0.8))
        + labs(x="Iteration", y=ylabel)
        + site_theme()
        + canvas(440, 300)
    )


def survival_curves(frame: pd.DataFrame, horizon: float, subject: str, band: pd.DataFrame | None = None):  # noqa: ANN201
    """Probability that a machine survives each time, for each prior, with the contract period marked.

    Args:
        frame: Rows with ``years``, ``survival`` and ``prior``.
        horizon: Length of the contract in years, drawn as a vertical reference.
        subject: Name of the prior that the post is about, drawn in blue; the others are slate, the third dashed.
        band: Rows with ``years``, ``low`` and ``high``, the interval of the survival of the subject over the posterior
            draws of the rate, drawn as a pale band behind its curve.

    Returns:
        The figure.
    """
    names = list(dict.fromkeys(frame["prior"]))
    colours = {name: BLUE if name == subject else SLATE for name in names}
    dashes = {name: "solid" if index < 2 else "dashed" for index, name in enumerate(names)}
    ends = frame[frame["years"] == frame["years"].max()].reset_index(drop=True)
    ends = ends.assign(x=frame["years"].max() + 0.2, y=spread(ends["survival"].tolist(), 0.07), label=ends["prior"])
    ribbon = (
        geom_ribbon(aes(x="years", ymin="low", ymax="high"), data=band, fill=tint(BLUE, 0.8), size=0, inherit_aes=False)
        if band is not None
        else geom_ribbon(
            aes(x="years", ymin="low", ymax="high"),
            data=pd.DataFrame({"years": [0.0], "low": [0.0], "high": [0.0]}),
            size=0,
            inherit_aes=False,
        )
    )
    return (
        ggplot(frame, aes("years", "survival", color="prior"))
        + ribbon
        + geom_vline(xintercept=horizon, color=SLATE, linetype="dotted", size=0.5)
        + geom_line(aes(linetype="prior"), size=1.3)
        + scale_color_manual(values=colours)
        + scale_linetype_manual(values=dashes)
        + label(ends, INK, size=5.2)
        + label(
            pd.DataFrame({"x": [horizon + 0.15], "y": [0.99], "label": [f"Contract: {horizon:g} years"]}),
            SLATE,
            size=5.2,
        )
        + scale_x_continuous(limits=[0, frame["years"].max() + 3.4])
        + scale_y_continuous(limits=[0, 1])
        + labs(x="Years in service", y="Probability of surviving")
        + site_theme()
        + canvas(440, 300)
    )


def pilot_record(machines: int, days: int, failure_days: list[int]):  # noqa: ANN201
    """The pilot as a record of machines: each runs until the end of the pilot, except a failed machine, which stops.

    Args:
        machines: Number of machines in the pilot.
        days: Length of the pilot in days.
        failure_days: Day of each failure.

    Returns:
        The figure: a line for each machine, hollow where it was still running, filled orange where it failed.

    Raises:
        ValueError: If there are more failures than machines or a failure falls outside the pilot.
    """
    if len(failure_days) > machines or any(day < 0 or day > days for day in failure_days):
        raise ValueError("the failures must be machines of the pilot and fall within it")
    stops = np.full(machines, float(days))
    stops[: len(failure_days)] = sorted(failure_days)
    frame = pd.DataFrame(
        {
            "y": np.arange(machines, 0, -1),
            "stop": stops,
            "kind": np.where(np.arange(machines) < len(failure_days), "Failed", "Running"),
        }
    )
    frame["zero"] = 0.0
    failed, running = frame[frame["kind"] == "Failed"], frame[frame["kind"] == "Running"]
    names = pd.DataFrame(
        {
            "x": failed["stop"] + 0.02 * days,
            "y": failed["y"],
            "label": [f"Failure, day {int(d)}" for d in failed["stop"]],
        }
    )
    end = pd.DataFrame({"x": [days - 0.02 * days], "y": [machines + 0.9], "label": [f"End of pilot, day {days}"]})
    return (
        ggplot(frame, aes(y="y"))
        + geom_vline(xintercept=days, color=SLATE, linetype="dotted", size=0.5)
        + geom_segment(aes(x="zero", xend="stop", yend="y", color="kind"), size=1.6)
        + geom_point(aes(x="stop"), data=running, shape=21, fill="white", color=BLUE, size=3.4, stroke=1.2)
        + geom_point(aes(x="stop"), data=failed, shape=16, color=ORANGE, size=4.2)
        + scale_color_manual(values={"Running": BLUE, "Failed": ORANGE})
        + label(names, INK, size=5.4)
        + label(end, SLATE, hjust=1.0, size=5.2)
        + scale_x_continuous(limits=[0, days * 1.28], breaks=[0, 30, 60, 91] if days == 91 else None)
        + scale_y_continuous(breaks=[], limits=[0.3, machines + 1.4])
        + labs(x="Days in the pilot", y="Machine")
        + site_theme()
        + canvas(440, 300)
    )


def prior_densities(priors: dict[str, tuple[float, float]], subject: str, grid: np.ndarray):  # noqa: ANN201
    """Exact Gamma densities of the failure rate under each prior, labelled with the weight of the prior.

    Args:
        priors: Gamma ``(shape, rate)`` of each prior; the rate is the weight of the prior in machine-years.
        subject: Name of the prior that the post is about, drawn in blue; the others are slate, the last dashed.
        grid: Failure rates at which the densities are drawn, per machine-year.

    Returns:
        The figure.
    """
    names = list(priors)
    frame = pd.concat(
        [
            pd.DataFrame({"rate": grid, "density": stats.gamma.pdf(grid, shape, scale=1 / rate), "prior": name})
            for name, (shape, rate) in priors.items()
        ],
        ignore_index=True,
    )
    tops = frame.loc[frame.groupby("prior")["density"].idxmax()].set_index("prior")
    ys = spread([float(tops.loc[name, "density"]) for name in names], 0.12 * float(tops["density"].max()))
    edge = float(grid.max())
    xs = [
        float(tops.loc[name, "rate"]) + 0.02 * edge if tops.loc[name, "rate"] > 0.05 * edge else 0.5 * edge
        for name in names
    ]
    ys = [
        y
        if tops.loc[name, "rate"] > 0.05 * edge
        else float(tops.loc[name, "density"]) + 0.12 * float(tops["density"].max())
        for name, y in zip(names, ys, strict=True)
    ]
    marks = pd.DataFrame({"x": xs, "y": ys, "label": [f"{name} ({priors[name][1]:g})" for name in names]})
    colours = {name: BLUE if name == subject else SLATE for name in names}
    dashes = {name: "solid" if index < len(names) - 1 else "dashed" for index, name in enumerate(names)}
    return (
        ggplot(frame, aes("rate", "density", color="prior"))
        + geom_line(aes(linetype="prior"), size=1.3)
        + scale_color_manual(values=colours)
        + scale_linetype_manual(values=dashes)
        + label(marks, INK, size=5.2)
        + scale_x_continuous(limits=[0, float(grid.max()) * 1.18])
        + labs(x="Failure rate (per machine-year)", y="Density")
        + site_theme()
        + canvas(440, 300)
    )


def life_intervals(curves: pd.DataFrame, intervals: pd.DataFrame, exact: tuple[float, float], subject: str):  # noqa: ANN201
    """Posterior of the mean life under each prior with its central interval shaded, above the exact interval.

    Each curve is the density of the mean life on a logarithmic axis, so that equal distances are equal ratios. The
    shaded part is the central interval, and the bar at the bottom is the exact interval of the pilot alone, which has
    no density because it comes from a frequentist method.

    Args:
        curves: Rows with ``life`` (years), ``density`` (per unit of log life) and ``prior``, in the order of the
            priors from top to bottom.
        intervals: One row for each prior with ``prior``, ``low`` and ``high``, in years.
        exact: Lower and upper limit of the exact interval, in years.
        subject: Name of the prior that the post is about, drawn in blue; the others are slate.

    Returns:
        The figure.
    """
    order = list(dict.fromkeys(curves["prior"]))
    bounds = intervals.set_index("prior")
    shaded = pd.concat(
        [
            frame[(frame["life"] >= bounds.loc[name, "low"]) & (frame["life"] <= bounds.loc[name, "high"])]
            for name, frame in curves.groupby("prior", sort=False)
        ]
    )
    fills = {name: tint(BLUE, 0.35) if name == subject else tint(SLATE, 0.55) for name in order}
    marks = pd.DataFrame(
        {
            "x": [float(bounds.loc[name, "high"]) * 1.15 for name in order],
            "prior": order,
            "label": [f"{bounds.loc[name, 'low']:.1f} to {bounds.loc[name, 'high']:.1f}" for name in order],
        }
    )
    bar = pd.DataFrame(
        {
            "x": [exact[0]],
            "xend": [exact[1]],
            "x2": [exact[1] * 1.12],
            "y": ["Exact, no prior"],
            "label": [f"{exact[0]:.1f} to {exact[1]:.0f}"],
        }
    )
    rows = ["Exact, no prior", *order]
    return (
        ggplot(curves, aes("life", "prior", height="density", fill="prior"))
        + geom_area_ridges(stat="identity", scale=0.95, color=INK, size=0.5, fill="white")
        + geom_area_ridges(
            aes("life", "prior", height="density", fill="prior"),
            data=shaded,
            stat="identity",
            scale=0.95,
            color=INK,
            size=0.5,
            inherit_aes=False,
        )
        + geom_segment(aes(x="x", xend="xend", y="y", yend="y"), data=bar, color=SLATE, size=2.0, inherit_aes=False)
        + geom_text(
            aes("x2", "y", label="label"),
            data=bar,
            hjust=0.0,
            size=5.2,
            color=INK,
            family=SITE_FONT,
            inherit_aes=False,
        )
        + geom_text(
            aes("x", "prior", label="label"),
            data=marks,
            nudge_y=0.25,
            hjust=0.0,
            size=5.2,
            color=INK,
            family=SITE_FONT,
            inherit_aes=False,
        )
        + scale_fill_manual(values=fills)
        + scale_x_log10(breaks=[0.5, 1, 2, 5, 10, 20, 50], limits=[0.4, 400])
        + scale_y_discrete(limits=rows[::-1])
        + labs(x="Mean life (years, logarithmic scale)", y="")
        + site_theme()
        + theme(axis_text_y=element_text(size=11))
        + canvas(440, 300)
    )


def rank_plot(table: pd.DataFrame):  # noqa: ANN201
    """Rank plot of the chains: the count of each chain in each rank bin against what uniform ranks would give.

    Args:
        table: The output of :func:`bayes.inference.rank_histogram`.

    Returns:
        The figure: one blue line for each chain and a grey band that holds 95% of the counts under uniform ranks.
    """
    bins = int(table["bin"].max()) + 1
    expected = float(table["expected"].iloc[0])
    length = round(expected * bins)
    low, high = stats.binom.ppf([0.025, 0.975], length, 1.0 / bins) / expected
    frame = table.assign(relative=table["count"] / table["expected"], chain=table["chain"].map("Chain {}".format))
    band = pd.DataFrame({"bin": np.arange(bins), "low": low, "high": high})
    top = max(1.6, float(frame["relative"].max()) + 0.1)
    note = pd.DataFrame({"x": [bins - 1.0], "y": [1.0], "label": ["Uniform ranks"]})
    return (
        ggplot(frame, aes("bin", "relative"))
        + geom_ribbon(
            aes(x="bin", ymin="low", ymax="high"), data=band, fill=tint(SLATE, 0.8), size=0, inherit_aes=False
        )
        + geom_hline(yintercept=1.0, color=SLATE, linetype="dotted", size=0.5)
        + geom_line(aes(group="chain"), color=BLUE, size=0.7, alpha=0.8)
        + label(note.assign(y=0.55), SLATE, hjust=1.0, size=5.2)
        + scale_y_continuous(limits=[0.4, top])
        + labs(x="Rank of the draw (bins)", y="Count against uniform")
        + site_theme()
        + canvas(440, 300)
    )


def sampler_agreement(draws: np.ndarray, shape: float, rate: float, bins: int = 40):  # noqa: ANN201
    """Histogram of the sampler's draws of the failure rate against the exact Gamma posterior.

    Args:
        draws: Draws of the failure rate, from all chains.
        shape: Shape of the exact Gamma posterior.
        rate: Rate of the exact Gamma posterior.
        bins: Number of bars of the histogram.

    Returns:
        The figure: pale bars for the draws and a blue line for the exact density.
    """
    values = np.asarray(draws, dtype=float).ravel()
    density, edges = np.histogram(values, bins=bins, density=True)
    bars = pd.DataFrame({"rate": (edges[:-1] + edges[1:]) / 2, "density": density})
    grid = np.linspace(edges[0], edges[-1], 300)
    line = pd.DataFrame({"rate": grid, "density": stats.gamma.pdf(grid, shape, scale=1 / rate)})
    top = float(line["density"].max())
    mode = float(grid[int(np.argmax(line["density"]))])
    names = pd.DataFrame(
        {
            "x": [mode + 0.08 * (grid[-1] - grid[0]), mode + 0.08 * (grid[-1] - grid[0])],
            "y": [top * 0.97, top * 0.84],
            "label": ["Exact posterior", "Draws of the sampler"],
        }
    )
    return (
        ggplot(bars, aes("rate", "density"))
        + geom_bar(stat="identity", width=0.95, fill=tint(SLATE, 0.55), color="white", size=0.3)
        + geom_line(data=line, color=BLUE, size=1.5)
        + label(names.iloc[[0]], BLUE, size=5.4)
        + label(names.iloc[[1]], SLATE, size=5.4)
        + labs(x="Failure rate (per machine-year)", y="Density")
        + site_theme()
        + canvas(440, 300)
    )


def repair_dots(cost: np.ndarray, price: float):  # noqa: ANN201
    """Quantile dotplot of the repair cost: each dot is an equally likely cost, orange where repairs exceed the price.

    Args:
        cost: Equally likely costs, from :func:`bayes.lifetime.repair_quantiles`.
        price: Price of the contract, drawn as a vertical reference.

    Returns:
        The figure; the dots above the price, counted out of all the dots, are the probability that repairs cost more,
        and the blue line is the expected cost.
    """
    values = np.sort(np.asarray(cost, dtype=float))
    bins = 30
    edges = np.linspace(0.0, float(values.max()) * 1.02, bins + 1)
    index = np.clip(np.digitize(values, edges) - 1, 0, bins - 1)
    stack = pd.Series(index).groupby(index).cumcount().to_numpy()
    above = values > price
    frame = pd.DataFrame(
        {
            "x": (edges[index] + edges[index + 1]) / 2,
            "y": stack + 0.5,
            "kind": np.where(above, "Above", "Below"),
        }
    )
    ceiling = max(17.0, float(stack.max()) + 2.0)
    marks = pd.DataFrame(
        {
            "x": [price + 0.015 * edges[-1]],
            "y": [ceiling - 1.0],
            "label": [f"{int(above.sum())} of {len(values)} above the price"],
        }
    )
    line = pd.DataFrame({"x": [price], "y": [0.0], "yend": [ceiling - 2.0]})
    mean = float(values.mean())
    expected = pd.DataFrame({"x": [mean], "y": [0.0], "yend": [ceiling - 2.0]})
    return (
        ggplot(frame, aes("x", "y"))
        + geom_segment(
            aes(x="x", y="y", xend="x", yend="yend"),
            data=line,
            color=SLATE,
            linetype="dotted",
            size=0.6,
            inherit_aes=False,
        )
        + geom_segment(aes(x="x", y="y", xend="x", yend="yend"), data=expected, color=BLUE, size=1.0, inherit_aes=False)
        + geom_point(aes(color="kind"), size=3.6)
        + scale_color_manual(values={"Above": ORANGE, "Below": tint(SLATE, 0.2)})
        + label(
            pd.DataFrame({"x": [mean + 0.015 * edges[-1]], "y": [ceiling - 3.0], "label": [f"Expected {mean:.1f}"]}),
            BLUE,
            size=5.2,
        )
        + label(marks, ORANGE_TEXT, size=5.4)
        + label(
            pd.DataFrame({"x": [price - 0.015 * edges[-1]], "y": [ceiling - 3.0], "label": [f"Price {price:g}"]}),
            SLATE,
            hjust=1.0,
            size=5.2,
        )
        + scale_y_continuous(breaks=[], limits=[0, ceiling])
        + labs(x="Cost of repairs over the contract (thousand euros)", y="")
        + site_theme()
        + canvas(440, 300)
    )


def mean_life_ridges(  # noqa: ANN201
    curves: pd.DataFrame, subject: str, reference: float, reference_name: str, pays_off: dict[str, float]
):
    """Posterior density of the mean life under each prior, with the area below the break-even life shaded.

    A mean life shorter than the break-even life means that repairs cost more than the price of the contract, so the
    shaded area is the probability that the contract pays off.

    Args:
        curves: Rows with ``life`` (years), ``density`` and ``prior``, in the order of the priors from top to bottom.
        subject: Name of the prior that the post is about, drawn in blue; the others are slate.
        reference: Mean life at which the contract breaks even, drawn as a dashed vertical line.
        reference_name: Name printed beside the line.
        pays_off: Posterior probability under each prior that the mean life is below ``reference``, printed at right.

    Returns:
        The figure.
    """
    order = list(dict.fromkeys(curves["prior"]))
    fills = {name: tint(BLUE, 0.35) if name == subject else tint(SLATE, 0.55) for name in order}
    right = float(curves["life"].max())
    shaded = curves[curves["life"] <= reference]
    marks = pd.DataFrame({"x": [reference + 0.02 * right], "y": [len(order) + 0.75], "label": [reference_name]})
    shares = pd.DataFrame(
        {"x": [right] * len(order), "prior": order, "label": [f"{pays_off[name]:.0%} pays off" for name in order]}
    )
    return (
        ggplot(curves, aes("life", "prior", height="density", fill="prior"))
        + geom_area_ridges(stat="identity", scale=2.2, color=INK, size=0.5)
        + geom_area_ridges(
            aes("life", "prior", height="density"),
            data=shaded,
            stat="identity",
            scale=2.2,
            fill=tint(ORANGE, 0.35),
            color=INK,
            size=0.5,
            inherit_aes=False,
        )
        + geom_vline(xintercept=reference, color=ORANGE, linetype="dashed", size=0.8)
        + geom_text(
            aes("x", "prior", label="label"),
            data=shares,
            nudge_y=0.3,
            hjust=1.0,
            size=5.2,
            color=INK,
            family=SITE_FONT,
            halo_width=2,
            halo_color="white",
            inherit_aes=False,
        )
        + scale_fill_manual(values=fills)
        + label(marks, ORANGE_TEXT, size=5.4)
        + scale_y_discrete(limits=order[::-1])
        + labs(x="Mean life (years)", y="")
        + site_theme()
        + theme(axis_text_y=element_text(size=11))
        + canvas(440, 300)
    )


def evidence_split(rows: pd.DataFrame, exposure: float):  # noqa: ANN201
    """Who supplies the evidence: the prior or the pilot, as shares of the machine-years that each is worth.

    A Gamma prior with rate ``b`` is worth ``b`` machine-years and the pilot ``exposure`` machine-years, and the
    posterior mean is the average of the prior mean and the pilot estimate with these weights, so the length of each
    segment is its weight in the posterior (see :func:`bayes.lifetime.data_weight`).

    Args:
        rows: One row for each prior with ``prior`` and ``weight`` (machine-years the prior is worth), in the order
            from top to bottom.
        exposure: Machine-years of the pilot.

    Returns:
        The figure: a bar of length one for each prior, slate for the prior and blue for the pilot.
    """
    weights = rows["weight"].to_numpy(dtype=float)
    pilot = exposure / (weights + exposure)
    order = [f"{name} ({weight:g})" for name, weight in zip(rows["prior"], weights, strict=True)]
    long = pd.DataFrame(
        {
            "prior": np.tile(order, 2),
            "share": np.concatenate([1.0 - pilot, pilot]),
            "source": np.repeat(["Prior", "Pilot"], len(order)),
        }
    )
    ends = pd.DataFrame({"x": [1.02] * len(order), "prior": order, "label": [f"{value:.0%}" for value in pilot]})
    heads = pd.DataFrame(
        {"x": [0.0, 1.0], "y": [len(order) + 0.75] * 2, "label": [f"Prior: {exposure:g} against its weight", "Pilot"]}
    )
    return (
        ggplot(long, aes(y="prior", x="share", fill="source"))
        + geom_bar(stat="identity", position="stack", orientation="y", width=0.62, color="white", size=0.4)
        + scale_fill_manual(values={"Prior": tint(SLATE, 0.45), "Pilot": BLUE}, breaks=["Prior", "Pilot"])
        + geom_text(
            aes("x", "prior", label="label"),
            data=ends,
            hjust=0.0,
            size=5.4,
            color=BLUE,
            family=SITE_FONT,
            inherit_aes=False,
        )
        + label(heads.iloc[[0]].assign(label="Weight of the prior"), SLATE, hjust=0.0, size=5.4)
        + label(heads.iloc[[1]].assign(label="Weight of the pilot"), BLUE, hjust=1.0, size=5.4)
        + scale_y_discrete(limits=order[::-1])
        + scale_x_continuous(limits=[0, 1.12], breaks=[0, 0.25, 0.5, 0.75, 1.0], format=".0%")
        + labs(x="Share of the posterior mean", y="")
        + site_theme()
        + theme(axis_text_y=element_text(size=11))
        + canvas(440, 300)
    )


def sensitivity_dots(rows: pd.DataFrame, threshold: float = 0.05):  # noqa: ANN201
    """Power-scaling sensitivity of the posterior to each prior and to the likelihood, against the notable level.

    Args:
        rows: One row for each prior with ``prior`` (name), ``weight`` (machine-years), ``sensitivity_prior`` and
            ``sensitivity_likelihood``, in the order from top to bottom.
        threshold: Sensitivity above which a change is called notable, drawn as a dotted reference.

    Returns:
        The figure: a filled blue point for the prior and a hollow slate point for the likelihood.
    """
    order = [f"{name} ({weight:g})" for name, weight in zip(rows["prior"], rows["weight"], strict=True)]
    frame = pd.DataFrame(
        {
            "prior": np.tile(order, 2),
            "value": np.concatenate([rows["sensitivity_prior"], rows["sensitivity_likelihood"]]),
            "source": np.repeat(["Prior", "Likelihood"], len(order)),
        }
    )
    first = rows.iloc[0]
    heads = pd.DataFrame(
        {
            "x": [float(first["sensitivity_prior"]), float(first["sensitivity_likelihood"])],
            "y": [len(order) + 0.45] * 2,
            "label": ["Prior", "Likelihood"],
        }
    )
    return (
        ggplot(frame, aes("value", "prior"))
        + geom_vline(xintercept=threshold, color=SLATE, linetype="dotted", size=0.6)
        + geom_point(aes(color="source", shape="source", fill="source"), size=4.2, stroke=1.4)
        + scale_color_manual(values={"Prior": BLUE, "Likelihood": SLATE})
        + scale_fill_manual(values={"Prior": BLUE, "Likelihood": "white"})
        + scale_shape_manual(values={"Prior": 21, "Likelihood": 21})
        + label(heads.iloc[[0]], BLUE, hjust=0.5, size=5.4)
        + label(heads.iloc[[1]], SLATE, hjust=0.5, size=5.4)
        + label(
            pd.DataFrame({"x": [threshold + 0.004], "y": [0.35], "label": [f"Notable above {threshold:g}"]}),
            SLATE,
            size=5.0,
        )
        + scale_y_discrete(limits=order[::-1])
        + labs(x="Sensitivity to a 1% change in the power", y="")
        + site_theme()
        + theme(axis_text_y=element_text(size=11))
        + canvas(440, 300)
    )


def updating_paths(paths: dict[str, pd.DataFrame], subject: str, failure_days: list[int]):  # noqa: ANN201
    """Posterior mean and interval of the failure rate through the pilot, for each prior, on a logarithmic axis.

    Args:
        paths: The output of :func:`bayes.lifetime.updating_path` for each prior.
        subject: Name of the prior that the post is about, drawn in blue; the others are slate.
        failure_days: Days of the failures, marked by an orange dotted line.

    Returns:
        The figure: a band and a mean line for each prior, so that a prior that holds shows as a flat band and a weak
        prior as a band that narrows and moves.
    """
    names = list(paths)
    frame = pd.concat([part.assign(prior=name) for name, part in paths.items()], ignore_index=True)
    colours = {name: BLUE if name == subject else SLATE for name in names}
    fills = {name: tint(BLUE, 0.78) if name == subject else tint(SLATE, 0.78) for name in names}
    last = frame[frame["day"] == frame["day"].max()].set_index("prior")
    ends = pd.DataFrame(
        {"x": float(frame["day"].max()) + 2.0, "y": [float(last.loc[name, "mean"]) for name in names], "label": names}
    )
    ribbons = [
        geom_ribbon(
            aes(x="day", ymin="lower", ymax="upper"),
            data=frame[frame["prior"] == name],
            fill=fills[name],
            size=0,
            inherit_aes=False,
        )
        for name in names
    ]
    marks = pd.DataFrame(
        {
            "x": [float(day) + 1.5 for day in failure_days],
            "y": [float(frame["lower"].min()) * 1.1],
            "label": [f"Failure, day {day}" for day in failure_days],
        }
    )
    figure = ggplot(frame, aes("day", "mean", color="prior"))
    for ribbon in ribbons:
        figure = figure + ribbon
    for day in failure_days:
        figure = figure + geom_vline(xintercept=day, color=ORANGE, linetype="dotted", size=0.8)
    return (
        figure
        + geom_line(size=1.5)
        + scale_color_manual(values=colours)
        + label(ends, INK, size=5.2)
        + label(marks, "#B3471B", size=5.0)
        + scale_x_continuous(limits=[0, float(frame["day"].max()) * 1.28])
        + scale_y_log10()
        + labs(x="Day of the pilot", y="Failure rate (log scale)")
        + site_theme()
        + canvas(440, 300)
    )


def settling_band(frame: pd.DataFrame):  # noqa: ANN201
    """Probability that the contract pays off after extra months of pilot, with the spread over possible pilots.

    Args:
        frame: The output of :func:`bayes.lifetime.settling`, with ``extra`` in machine-years, which equal months for
            twelve machines.

    Returns:
        The figure: the average in blue, which stays at the current probability, the central band pale, and the levels
        0.1 and 0.9 dotted.
    """
    names = pd.DataFrame(
        {
            "x": [float(frame["extra"].max()) * 0.98] * 2,
            "y": [0.93, 0.07],
            "label": ["Settled: pays off", "Settled: does not"],
        }
    )
    start = pd.DataFrame(
        {
            "x": [float(frame["extra"].max()) * 0.02],
            "y": [float(frame["mean"].iloc[0]) + 0.05],
            "label": [f"Average stays at {frame['mean'].iloc[0]:.2f}"],
        }
    )
    return (
        ggplot(frame, aes("extra"))
        + geom_hline(yintercept=0.9, color=SLATE, linetype="dotted", size=0.5)
        + geom_hline(yintercept=0.1, color=SLATE, linetype="dotted", size=0.5)
        + geom_ribbon(aes(ymin="lower", ymax="upper"), fill=tint(BLUE, 0.78), size=0)
        + geom_line(aes(y="mean"), color=BLUE, size=1.5)
        + label(names, SLATE, hjust=1.0, size=5.0)
        + label(start, BLUE, size=5.2)
        + scale_y_continuous(limits=[0, 1], breaks=[0, 0.25, 0.5, 0.75, 1])
        + labs(x="Extra months of pilot of the twelve machines", y="Probability that the contract pays off")
        + site_theme()
        + canvas(440, 300)
    )


def settled_share(frame: pd.DataFrame, subject: str | None = None):  # noqa: ANN201
    """Share of the pilots that might happen after which the decision is settled, against the extra months.

    Args:
        frame: The output of :func:`bayes.lifetime.settling`, with a ``prior`` column to draw one line for each prior.
        subject: Name of the prior that the post is about, drawn in blue; the others are slate.

    Returns:
        The figure: one line for each prior, labelled at its end with the share at the largest amount.
    """
    if "prior" not in frame:
        frame = frame.assign(prior="All")
    names = list(dict.fromkeys(frame["prior"]))
    last = frame.sort_values("extra").groupby("prior").tail(1).set_index("prior").loc[names]
    ys = spread([float(last.loc[name, "settled"]) for name in names], 0.08)
    ends = pd.DataFrame(
        {
            "x": float(frame["extra"].max()) + 0.4,
            "y": ys,
            "label": [
                f"{name}: {last.loc[name, 'settled']:.0%}" if name != "All" else f"{last.loc[name, 'settled']:.0%}"
                for name in names
            ],
        }
    )
    colours = {name: BLUE if name == (subject or names[0]) else SLATE for name in names}
    return (
        ggplot(frame, aes("extra", "settled", color="prior"))
        + geom_line(size=1.5)
        + scale_color_manual(values=colours)
        + label(ends, INK, size=5.2)
        + scale_x_continuous(limits=[0, float(frame["extra"].max()) * 1.3])
        + scale_y_continuous(limits=[0, 1], breaks=[0, 0.25, 0.5, 0.75, 1], format=".0%")
        + labs(x="Extra months of pilot of the twelve machines", y="Share of pilots that settle the decision")
        + site_theme()
        + canvas(440, 300)
    )
