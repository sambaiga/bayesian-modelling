"""Figures of the post on choosing the number of groups of load profiles without labels.

Every function draws one panel at 440 by 300 pixels in the style of the site: blue for the subject and for a correct
choice, slate for references and context, orange for what to notice (a wrong choice or a misleading group), direct
labels with a white halo, and a one-row legend below the axis where marks of several kinds share a panel. A function
reads the tables of :mod:`bayes.clustering.choice` and decides nothing about them.
"""

from __future__ import annotations

from collections.abc import Mapping

from lets_plot import (
    aes,
    element_blank,
    geom_bar,
    geom_line,
    geom_point,
    geom_segment,
    geom_vline,
    ggplot,
    guide_legend,
    guides,
    labs,
    scale_color_manual,
    scale_fill_manual,
    scale_shape_manual,
    scale_x_continuous,
    scale_y_continuous,
    scale_y_discrete,
    theme,
)
import numpy as np
import pandas as pd

from .hierarchy import label, tint
from .theme import BLUE, INK, ORANGE, SLATE, canvas, site_theme

CANDIDATES = [2, 3, 4, 5, 6, 7, 8]


def _long(rows: np.ndarray, hours: np.ndarray, kind: str) -> pd.DataFrame:
    """Curves in long form, one line per row, named by ``kind`` and the row number."""
    return pd.DataFrame(
        {
            "hour": np.tile(hours, len(rows)),
            "share": rows.ravel(),
            "meter": np.repeat([f"{kind}{number}" for number in range(len(rows))], len(hours)),
        }
    )


def day_shapes(shapes: np.ndarray, truth: np.ndarray, names: tuple[str, ...]):  # noqa: ANN201
    """The mean day of every meter, the mean of each planted pattern, and the meters without a routine.

    Args:
        shapes: Peak-normalised mean days, one row per meter, at equal steps over 24 hours.
        truth: Pattern index of each row, ``-1`` for a meter without a routine.
        names: Name of each pattern, in the order of the indices.

    Returns:
        The figure.

    Raises:
        ValueError: If no meter lacks a routine, since the figure is about those meters.
    """
    irregular = truth < 0
    if not irregular.any():
        raise ValueError("the population needs at least one meter without a routine")
    hours = np.arange(shapes.shape[1]) * 24 / shapes.shape[1]
    regular = _long(shapes[~irregular], hours, "regular")
    wandering = _long(shapes[irregular], hours, "irregular")
    means = np.vstack([shapes[truth == index].mean(axis=0) for index in range(len(names))])
    centre = _long(means, hours, "mean")
    peaks = means.argmax(axis=1)
    notes = pd.DataFrame(
        {
            "x": np.minimum(hours[peaks], 19.0),
            "y": means.max(axis=1) + 0.07,
            "label": [name.capitalize() for name in names],
        }
    )
    count = int(irregular.sum())
    words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}.get(count, str(count))
    noun = "meter" if count == 1 else "meters"
    remark = pd.DataFrame({"x": [0.3], "y": [1.12], "label": [f"{words} {noun} without a routine (orange)"]})
    return (
        ggplot()
        + geom_line(aes("hour", "share", group="meter"), data=regular, color=tint(SLATE, 0.75), size=0.3)
        + geom_line(aes("hour", "share", group="meter"), data=wandering, color=ORANGE, size=0.9)
        + geom_line(aes("hour", "share", group="meter"), data=centre, color=BLUE, size=1.6)
        + label(notes, BLUE, size=5.0)
        + label(remark, INK, size=5.0)
        + scale_x_continuous(limits=[0.0, 24.0], breaks=[0, 6, 12, 18, 24])
        + scale_y_continuous(limits=[0.0, 1.18], breaks=[0.0, 0.5, 1.0])
        + labs(x="Hour of the day", y="Share of the daily peak")
        + site_theme()
        + canvas(440, 300)
    )


def rule_choices(chosen: Mapping[str, int], planted: int):  # noqa: ANN201
    """The number of groups that each rule chooses on one population, against the planted number.

    Args:
        chosen: Rule name to its choice, as :func:`bayes.clustering.choice.choices` returns it.
        planted: The planted number of groups.

    Returns:
        The figure.
    """
    frame = pd.DataFrame({"rule": list(chosen), "k": list(chosen.values())})
    frame["verdict"] = np.where(frame["k"].eq(planted), "Planted number", "Another number")
    order = list(frame.sort_values(["k", "rule"], ascending=[False, False])["rule"])
    notes = pd.DataFrame({"x": frame["k"] + 0.25, "y": frame["rule"], "label": frame["k"].astype(str)})
    # The bottom row holds the largest choice, so the label beside the planted line does not cover a point.
    reference = pd.DataFrame({"x": [planted + 0.08], "y": [order[0]], "label": [f"Planted, {planted}"]})
    return (
        ggplot(frame, aes("k", "rule", color="verdict"))
        + geom_vline(xintercept=planted, color=SLATE, linetype="dotted", size=0.8)
        + geom_point(size=4.0)
        + label(notes, INK, size=5.0)
        + label(reference, SLATE, size=4.6)
        + scale_color_manual(values={"Planted number": BLUE, "Another number": ORANGE})
        + scale_y_discrete(limits=order)
        + scale_x_continuous(limits=[1.6, 8.6], breaks=CANDIDATES)
        + labs(x="Number of groups chosen, K", y="")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank())
        + guides(color=guide_legend(nrow=1))
        + canvas(440, 300)
    )


def borda_scores(frame: pd.DataFrame, minimum: int):  # noqa: ANN201
    """The weighted Borda score of every candidate, with the candidates that a minimum group size removes.

    The choice without a minimum is orange when the minimum removes it, the choice with the minimum is blue, other
    admissible candidates are slate and removed candidates are pale, each labelled with the size of its smallest group.

    Args:
        frame: Table of :func:`bayes.clustering.choice.scores`.
        minimum: The minimum group size used for ``admissible``.

    Returns:
        The figure.
    """
    tone = np.select(
        [frame["chosen"], frame["top"] & ~frame["admissible"], frame["admissible"]],
        ["Chosen with the minimum", "First without the minimum", "Admissible"],
        default=f"Group under {minimum}",
    )
    bars = frame.assign(tone=tone)
    top = float(bars["score"].max())
    sizes = pd.DataFrame(
        {
            "x": bars["k"],
            "y": bars["score"] + 0.04 * top,
            "label": [f"{size}" for size in bars["smallest"]],
        }
    )
    title = pd.DataFrame({"x": [1.55], "y": [1.2 * top], "label": ["Size of the smallest group above each bar"]})
    colours = {
        "Chosen with the minimum": BLUE,
        "First without the minimum": ORANGE,
        "Admissible": tint(SLATE, 0.45),
        f"Group under {minimum}": tint(SLATE, 0.82),
    }
    return (
        ggplot(bars, aes("k", "score", fill="tone"))
        + geom_bar(stat="identity", width=0.65, color="rgba(0,0,0,0)")
        + label(sizes, INK, hjust=0.5, size=4.8)
        + label(title, SLATE, size=4.6)
        + scale_fill_manual(values=colours, limits=[name for name in colours if name in set(tone)])
        + scale_x_continuous(breaks=list(bars["k"]))
        + scale_y_continuous(limits=[0.0, 1.27 * top])
        + labs(x="Number of groups, K", y="Weighted Borda score")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank())
        + guides(fill=guide_legend(nrow=2))
        + canvas(440, 300)
    )


CHECKS = {
    "strengthexcess": "Prediction strength",
    "stabilityexcess": "Stability of the least stable group",
    "subsampleexcess": "Agreement across subsamples",
}


def excess_checks(calibrated: pd.DataFrame):  # noqa: ANN201
    """The excess of each resampling check over structureless data of the same range, for each candidate.

    Args:
        calibrated: Table of :func:`milia.cluster.stability.calibrated`.

    Returns:
        The figure.
    """
    frame = calibrated[["k", *CHECKS]].melt(id_vars="k", var_name="check", value_name="excess")
    frame["check"] = frame["check"].map(CHECKS)
    styles = {
        "Prediction strength": (BLUE, 21),
        "Stability of the least stable group": (SLATE, 22),
        "Agreement across subsamples": (INK, 24),
    }
    zero = pd.DataFrame({"x": [float(frame["k"].min()) - 0.4], "y": [0.04], "label": ["Chance"]})
    return (
        ggplot(frame, aes("k", "excess", color="check", shape="check"))
        + geom_segment(
            aes(x="x", xend="xend", y="y", yend="y"),
            data=pd.DataFrame({"x": [frame["k"].min() - 0.4], "xend": [frame["k"].max() + 0.4], "y": [0.0]}),
            color=SLATE,
            linetype="dotted",
            size=0.8,
            inherit_aes=False,
        )
        + geom_line(size=1.0)
        + geom_point(fill="white", size=3.4, stroke=1.2)
        + label(zero, SLATE, size=4.6)
        + scale_color_manual(values={name: style[0] for name, style in styles.items()})
        + scale_shape_manual(values={name: style[1] for name, style in styles.items()})
        + scale_x_continuous(breaks=sorted(frame["k"].unique()))
        + scale_y_continuous(limits=[min(-0.05, float(frame["excess"].min())), 1.0])
        + labs(x="Number of groups, K", y="Excess over chance")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank())
        + guides(color=guide_legend(nrow=2), shape=guide_legend(nrow=2))
        + canvas(440, 300)
    )


def recovery_change(table: pd.DataFrame, noise: float, minimum: int):  # noqa: ANN201
    """How many populations each rule recovers the planted number in, without and with a minimum group size.

    Args:
        table: Table of :func:`bayes.clustering.choice.recovery`.
        noise: The noise level drawn.
        minimum: The minimum group size of the ``minimum`` column, named in the legend.

    Returns:
        The figure.

    Raises:
        ValueError: If the table holds no row at this noise level.
    """
    rows = table[np.isclose(table["noise"], noise)]
    if rows.empty:
        raise ValueError(f"no row at noise {noise}")
    order = list(rows.sort_values(["minimum", "none"], na_position="first")["rule"])
    total = int(rows["populations"].max())
    names = {"none": "No minimum", "minimum": f"Minimum of {minimum}"}
    points = rows.melt(id_vars="rule", value_vars=list(names), var_name="kind", value_name="count").dropna()
    points["kind"] = points["kind"].map(names)
    links = rows.dropna(subset=["minimum"])
    notes = pd.DataFrame(
        {
            "x": rows[["none", "minimum"]].max(axis=1) + 1.8,
            "y": rows["rule"],
            "label": [
                f"{int(none)}" if np.isnan(after) else f"{int(none)} to {int(after)}"
                for none, after in zip(rows["none"], rows["minimum"], strict=True)
            ],
        }
    )
    return (
        ggplot()
        + geom_segment(
            aes(x="none", xend="minimum", y="rule", yend="rule"), data=links, color=tint(SLATE, 0.5), size=1.0
        )
        + geom_point(aes("count", "rule", color="kind", fill="kind"), data=points, shape=21, size=3.6, stroke=1.2)
        + label(notes, INK, size=4.8)
        + scale_color_manual(values={names["none"]: SLATE, names["minimum"]: BLUE})
        + scale_fill_manual(values={names["none"]: "white", names["minimum"]: BLUE})
        + scale_y_discrete(limits=order)
        + scale_x_continuous(limits=[0.0, total + 8.0], breaks=[0, 10, 20, total])
        + labs(x=f"Populations recovering the planted K, of {total}", y="")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank())
        + guides(color=guide_legend(nrow=1), fill=guide_legend(nrow=1))
        + canvas(440, 300)
    )


def rank_against_chance(frame: pd.DataFrame):  # noqa: ANN201
    """The excess over chance of each candidate, with the rank's choice and the candidate of largest excess.

    Args:
        frame: Table of :func:`bayes.clustering.choice.against_chance`.

    Returns:
        The figure.
    """
    ranked = int(frame.loc[frame["rank"], "k"].iloc[0])
    largest = frame.loc[frame["largest"]].iloc[0]
    # A negative excess is the failure this check exists to show, so the axis always reaches below zero to hold it.
    top = max(float(frame["excess"].max()), 0.1)
    bottom = min(float(frame["excess"].min()) - 0.05, 0.0)
    notes = pd.DataFrame(
        {
            "x": [ranked + 0.06, float(largest["k"]) + 0.12],
            "y": [1.22 * top, float(largest["excess"]) + 0.03],
            "label": [f"Rank's choice, K = {ranked}", f"Largest excess, K = {int(largest['k'])}"],
        }
    )
    return (
        ggplot(frame, aes("k", "excess"))
        + geom_vline(xintercept=ranked, color=SLATE, linetype="dotted", size=0.8)
        + geom_line(color=BLUE, size=1.6)
        + geom_point(shape=21, fill="white", color=BLUE, size=3.4, stroke=1.2)
        + geom_point(aes("k", "excess"), data=frame[frame["largest"]], color=ORANGE, size=4.2, inherit_aes=False)
        + label(notes.iloc[[0]], SLATE, size=4.8)
        + label(notes.iloc[[1]], INK, size=4.8)
        + scale_x_continuous(breaks=list(frame["k"]))
        + scale_y_continuous(limits=[bottom, 1.3 * top])
        + labs(x="Number of groups, K", y="Excess over chance")
        + site_theme()
        + canvas(440, 300)
    )
