"""Figures of the first post of the agriculture series: the story of a season, the record alone and one update.

Every function draws one panel at 440 by 300 pixels in the style of the site: a blue subject, slate for the record and
the comparison, orange for what to notice, direct labels with a white halo and a one-row legend below the axis where
several lines share a panel. A function reads the numbers that a tested function of ``bayes.climate`` returns and
decides nothing about them.
"""

from __future__ import annotations

from lets_plot import (
    aes,
    arrow,
    element_blank,
    geom_bar,
    geom_line,
    geom_point,
    geom_rect,
    geom_segment,
    geom_vline,
    ggplot,
    guide_legend,
    guides,
    labs,
    scale_color_manual,
    scale_fill_manual,
    scale_linetype_manual,
    scale_shape_manual,
    scale_size_manual,
    scale_x_continuous,
    scale_y_continuous,
    scale_y_discrete,
    theme,
)
import numpy as np
import pandas as pd
from scipy.stats import norm

from bayes.climate.onset import WINDOW_DAYS as WINDOW, SeasonStory

from .hierarchy import label, tint
from .theme import BLUE, INK, ORANGE, SLATE, canvas, site_theme

MONTHS = {"breaks": [1, 31, 62, 92], "labels": ["1 Nov", "1 Dec", "1 Jan", "31 Jan"]}


def _date(story: SeasonStory, day: int) -> str:
    stamp = story.dates[day - 1]
    return f"{stamp.day} {stamp:%b}"


def season_rain(story: SeasonStory, record_day: float):  # noqa: ANN201
    """The daily rain of one season with the first fall that triggered the search, the dry run and the onset.

    The three days of the trigger are orange, the seven dry days that made it a false start are a pale band, the
    day that the record of all seasons marks as best is dotted, and the onset is the blue line.

    Args:
        story: The result of :func:`bayes.climate.onset.season_story`.
        record_day: The planting day of least loss under the record, counted as elapsed days.

    Returns:
        The figure.

    Raises:
        ValueError: If the season has no trigger or no onset to draw.
    """
    if story.trigger is None or story.onset is None or story.trigger_days is None:
        raise ValueError("the season needs a trigger and an onset")
    days = np.arange(1, WINDOW + 1)
    bars = pd.DataFrame(
        {
            "day": days,
            "rain": np.nan_to_num(story.rain),
            "kind": np.where(np.isin(days, story.trigger_days), "trigger", "rain"),
        }
    )
    valid = [day for day in story.trigger_days if 1 <= day <= WINDOW]  # a trigger can start before the window opens
    top = max(30.0, 1.7 * float(np.nanmax(np.append(story.rain, 0.0))))
    plot = ggplot()
    if story.dry_start is not None and story.dry_end is not None:
        band = pd.DataFrame({"a": [story.dry_start - 0.5], "b": [story.dry_end + 0.5], "low": [0.0], "high": [top]})
        plot += geom_rect(
            aes(xmin="a", xmax="b", ymin="low", ymax="high"),
            data=band,
            fill=tint(SLATE, 0.88),
            color="rgba(0,0,0,0)",
            inherit_aes=False,
        )
    early = story.trigger < WINDOW / 2  # the label of an early trigger runs to its right, of a late one to its left
    peak = float(np.nanmax(np.append(story.rain[np.asarray(valid) - 1], 0.0)))
    notes = [
        (
            story.trigger - 0.6 if early else story.trigger - 1.5,
            0.95 * top,
            f"First 20 mm in three days, {_date(story, story.trigger)}",
            ORANGE,
            0.0 if early else 1.0,
        ),
        (record_day - 1.5, 0.80 * top, f"Record's best day, {_date(story, round(record_day))}", SLATE, 1.0),
        (story.onset - 1.5, 0.64 * top, f"Onset, {_date(story, story.onset)}", BLUE, 1.0),
    ]
    if story.dry_start is not None and story.dry_end is not None:
        notes.append((story.dry_start - 0.4, 0.25 * top, "Seven dry days", SLATE, 0.0))
    if not early:  # a leader from the high label down to the bars; an early label stands right above its bars
        leader = pd.DataFrame(
            {"x": [story.trigger - 1.5], "xend": [story.trigger - 0.5], "y": [0.92 * top], "yend": [peak + 1.0]}
        )
        plot += geom_segment(
            aes(x="x", xend="xend", y="y", yend="yend"), data=leader, color=ORANGE, size=0.6, inherit_aes=False
        )
    plot = (
        plot
        + geom_bar(aes("day", "rain", fill="kind"), data=bars, stat="identity", width=0.85, color="rgba(0,0,0,0)")
        + geom_vline(xintercept=record_day, color=SLATE, linetype="dotted", size=0.8)
        + geom_vline(xintercept=story.onset, color=BLUE, size=1.4)
        + scale_fill_manual(values={"rain": tint(SLATE, 0.4), "trigger": ORANGE})
    )
    for x, y, text, colour, hjust in notes:
        plot += label(pd.DataFrame({"x": [x], "y": [y], "label": [text]}), colour, hjust=hjust, size=5.0)
    return (
        plot
        + scale_x_continuous(limits=[0.0, WINDOW + 1.0], breaks=MONTHS["breaks"], labels=MONTHS["labels"])
        + scale_y_continuous(limits=[0.0, top], breaks=[0, 10, 20])
        + labs(x="Day of the window", y="Rain (mm a day)")
        + site_theme()
        + canvas(440, 300)
    )


def false_start_share(counts: pd.DataFrame, highlight: str = "Dodoma"):  # noqa: ANN201
    """The share of seasons in which the first heavy fall was a false start, for each region.

    Args:
        counts: The result of :func:`bayes.climate.onset.false_start_counts`.
        highlight: The region of the story, drawn in blue.

    Returns:
        The figure.
    """
    order = list(counts.sort_values("share")["region"])  # the first region is drawn at the bottom
    frame = counts.assign(
        percent=100.0 * counts["share"], tone=np.where(counts["region"] == highlight, "story", "other")
    )
    notes = pd.DataFrame(
        {
            "x": frame["percent"] + 2.0,
            "y": frame["region"],
            "label": [
                f"{int(failures)} of {int(total)}"
                for failures, total in zip(frame["false_starts"], frame["seasons"], strict=True)
            ],
        }
    )
    return (
        ggplot(frame, aes("percent", "region", fill="tone"))
        + geom_bar(stat="identity", orientation="y", width=0.6, color="rgba(0,0,0,0)")
        + scale_fill_manual(values={"story": BLUE, "other": tint(SLATE, 0.45)})
        + label(notes, INK, size=5.0)
        + scale_y_discrete(limits=order)
        + scale_x_continuous(limits=[0.0, 100.0], breaks=[0, 25, 50, 75, 100])
        + labs(x="Seasons with a false start (%)", y="")
        + site_theme()
        + canvas(440, 300)
    )


def loss_by_ratio(days: np.ndarray, results: dict[float, dict], example: float = 30.0):  # noqa: ANN201
    """The expected loss of each planting day for several costs of a false start, with the best day of each.

    The example ratio is the blue subject; the others are slate, one solid and one dashed, and a legend below the
    axis names them.

    Args:
        days: Candidate planting days.
        results: For each ratio, the output of :func:`bayes.climate.decision.optimal_day` (``curve``, ``day``).
        example: The ratio drawn as the subject.

    Returns:
        The figure.

    Raises:
        ValueError: If the example is not among the ratios.
    """
    if example not in results:
        raise ValueError("the example ratio must be one of the ratios")
    names = {ratio: f"{ratio:.0f} to 1" for ratio in results}
    others = [ratio for ratio in results if ratio != example]
    styles = {names[example]: ("solid", 1.7, BLUE)}
    for number, ratio in enumerate(others):
        styles[names[ratio]] = ("solid" if number % 2 == 0 else "dashed", 1.0, SLATE)
    curves = pd.concat(
        [
            pd.DataFrame({"day": days, "loss": result["curve"], "ratio": names[ratio]})
            for ratio, result in results.items()
        ]
    )
    best = pd.DataFrame(
        {
            "day": [result["day"] for result in results.values()],
            "loss": [result["loss"] for result in results.values()],
            "ratio": [names[ratio] for ratio in results],
        }
    )
    return (
        ggplot(curves, aes("day", "loss", color="ratio", linetype="ratio", size="ratio"))
        + geom_line()
        + geom_point(
            aes("day", "loss", color="ratio"),
            data=best,
            shape=21,
            fill="white",
            size=3.6,
            stroke=1.2,
            inherit_aes=False,
        )
        + scale_color_manual(values={name: style[2] for name, style in styles.items()})
        + scale_linetype_manual(values={name: style[0] for name, style in styles.items()})
        + scale_size_manual(values={name: style[1] for name, style in styles.items()})
        + scale_x_continuous(limits=[1.0, float(WINDOW)], breaks=[1, 30, 60, 92])
        + labs(x="Planting day (1 November is day 1)", y="Expected loss, days")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank())
        + guides(color=guide_legend(nrow=1), linetype=guide_legend(nrow=1), size=guide_legend(nrow=1))
        + canvas(440, 300)
    )


def region_ranges(summary: pd.DataFrame):  # noqa: ANN201
    """The best planting day of each region with the days nearly as good and the median onset.

    Args:
        summary: The result of :func:`bayes.climate.onset_tables.regional_summary`.

    Returns:
        The figure, the region with the latest best day at the bottom.
    """
    order = list(summary.sort_values("best_day", ascending=False)["region"])
    marks = pd.concat(
        [
            summary.assign(x=summary["best_day"], kind="Best day"),
            summary.assign(x=summary["median"], kind="Median onset"),
        ]
    )
    notes = summary[summary["after_window"] > 0].assign(
        x=96.0, text=lambda f: f["after_window"].map("{:.0%} no onset".format)
    )
    return (
        ggplot()
        + geom_segment(
            aes(x="plateau_from", xend="plateau_to", y="region", yend="region"),
            data=summary,
            size=9,
            color=tint(BLUE, 0.72),
        )
        + geom_point(aes("x", "region", shape="kind", color="kind"), data=marks, fill="white", size=4.0, stroke=1.4)
        + scale_shape_manual(values={"Best day": 21, "Median onset": 18})
        + scale_color_manual(values={"Best day": BLUE, "Median onset": SLATE})
        + label(notes.rename(columns={"region": "y", "text": "label"})[["x", "y", "label"]], ORANGE, size=5.0)
        + scale_y_discrete(limits=order)
        + scale_x_continuous(limits=[20.0, 125.0], breaks=[30, 45, 60, 75, 90])
        + labs(x="Planting day (1 November is day 1)", y="")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank())
        + guides(color=guide_legend(nrow=1), shape=guide_legend(nrow=1))
        + canvas(440, 300)
    )


def slope_update(updates: pd.DataFrame, data: str, limits: tuple[float, float] = (-0.6, 0.3)):  # noqa: ANN201
    """The prior, the least squares slope and the posterior of the slope of the log onset day on the dipole.

    The physical prior is dashed blue and its posterior solid blue; the posterior of the weak prior is thin slate, and
    the weak prior itself, which is nearly flat, is not drawn. The ring on the axis is the least squares slope of the
    data, and the share of the posterior precision that comes from the physical prior is written beside its posterior.

    Args:
        updates: The result of :func:`bayes.climate.onset_tables.slope_update_frame`, with priors ``Physical`` and
            ``Weak``.
        data: The set of regions to draw, as in the ``data`` column.
        limits: Range of the slope shown.

    Returns:
        The figure.

    Raises:
        ValueError: If the set has no physical and weak rows.
    """
    rows = updates[updates["data"] == data].set_index("prior")
    if not {"Physical", "Weak"} <= set(rows.index):
        raise ValueError("the update needs a physical and a weak prior")
    grid = np.linspace(limits[0], limits[1], 400)
    physical, weak = rows.loc["Physical"], rows.loc["Weak"]
    names = ("Physical prior", "Physical posterior", "Weak posterior")
    curves = pd.concat(
        [
            pd.DataFrame({"x": grid, "y": norm.pdf(grid, physical["centre"], physical["spread"]), "curve": names[0]}),
            pd.DataFrame({"x": grid, "y": norm.pdf(grid, physical["mean"], physical["sd"]), "curve": names[1]}),
            pd.DataFrame({"x": grid, "y": norm.pdf(grid, weak["mean"], weak["sd"]), "curve": names[2]}),
        ]
    )
    peak = float(curves["y"].max())
    point = pd.DataFrame({"x": [physical["least_squares"]], "y": [0.0]})
    notes = pd.DataFrame(
        {
            "x": [physical["mean"] + 1.5 * physical["sd"]],
            "y": [0.92 * peak],
            "label": [f"Prior share {physical['prior_share']:.1%}"],
        }
    )
    return (
        ggplot(curves, aes("x", "y", color="curve", linetype="curve", size="curve"))
        + geom_line()
        + geom_point(
            aes("x", "y"), data=point, color=INK, shape=21, fill="white", size=4.2, stroke=1.4, inherit_aes=False
        )
        + label(notes, BLUE, size=5.0)
        + scale_color_manual(values={names[0]: BLUE, names[1]: BLUE, names[2]: SLATE})
        + scale_linetype_manual(values={names[0]: "dashed", names[1]: "solid", names[2]: "solid"})
        + scale_size_manual(values={names[0]: 1.0, names[1]: 1.7, names[2]: 1.0})
        + scale_x_continuous(limits=list(limits))
        + labs(x="Slope of the log onset day", y="")
        + site_theme()
        + theme(
            legend_position="bottom",
            legend_title=element_blank(),
            axis_line_y=element_blank(),
            axis_text_y=element_blank(),
            axis_ticks_y=element_blank(),
        )
        + guides(color=guide_legend(nrow=2), linetype=guide_legend(nrow=2), size=guide_legend(nrow=2))
        + canvas(440, 300)
    )


def rule_shift(comparison: pd.DataFrame, reference: str, other: str):  # noqa: ANN201
    """The median onset of each region under two rules of the onset, joined by an arrow from one to the other.

    Args:
        comparison: The result of :func:`bayes.climate.onset.compare_rules` for at least the two rules.
        reference: The rule the arrow starts from, drawn in slate.
        other: The rule the arrow points to, drawn in blue.

    Returns:
        The figure, the region with the latest onset under the reference rule at the bottom, with the seasons without
        an onset under each rule written at the right in orange where either rule has one.

    Raises:
        ValueError: If either rule is missing from the comparison.
    """
    missing = {reference, other} - set(comparison["rule"])
    if missing:
        raise ValueError(f"the comparison has no rule {sorted(missing)}")
    start = comparison[comparison["rule"] == reference].set_index("region")
    end = comparison[comparison["rule"] == other].set_index("region").reindex(start.index)
    pairs = pd.DataFrame({"region": start.index, "start": start["median"].to_numpy(), "end": end["median"].to_numpy()})
    order = list(pairs.sort_values("start", ascending=False)["region"])
    marks = pd.concat(
        [
            pairs.assign(x=pairs["start"], rule=reference),
            pairs.assign(x=pairs["end"], rule=other),
        ]
    )
    censored = pd.DataFrame(
        {"y": start.index, "before": start["censored"].to_numpy(), "after": end["censored"].to_numpy()}
    )
    censored = censored[(censored["before"] > 0) | (censored["after"] > 0)]
    notes = censored.assign(
        x=72.0,
        label=[f"{int(a)} to {int(b)} no onset" for a, b in zip(censored["before"], censored["after"], strict=True)],
    )[["x", "y", "label"]]
    return (
        ggplot()
        + geom_segment(
            aes(x="start", xend="end", y="region", yend="region"),
            data=pairs,
            color=tint(SLATE, 0.35),
            size=0.8,
            arrow=arrow(length=6, type="closed"),
            spacer=5,
        )
        + geom_point(aes("x", "region", color="rule", fill="rule"), data=marks, shape=21, size=3.6, stroke=1.2)
        + scale_color_manual(values={reference: SLATE, other: BLUE})
        + scale_fill_manual(values={reference: "white", other: BLUE})
        + label(notes, ORANGE, size=5.0)
        + scale_y_discrete(limits=order)
        + scale_x_continuous(limits=[0.0, 100.0], breaks=[1, 31, 62, 92], labels=["1 Nov", "1 Dec", "1 Jan", "31 Jan"])
        + labs(x="Median onset day", y="")
        + site_theme()
        + theme(legend_position="bottom", legend_title=element_blank())
        + guides(color=guide_legend(nrow=1), fill=guide_legend(nrow=1))
        + canvas(440, 300)
    )
