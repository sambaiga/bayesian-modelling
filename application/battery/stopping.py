"""A stopping rule tested on many cells: stops set by the share of cells that have failed.

The cycle at which a test is stopped means little across batches whose lives differ by a factor of ten, but the share of
the batch that has failed means the same everywhere. A stop at a share ``p`` is the cycle of the ``ceil(p * n)``-th
failure, so that exactly that many cells have a known life and the rest are running. At each stop the proven life (a
rating at the stop) and a straight line through the last cycles are scored on the running cells, with the loss of the
rating at the 10% quantile, as in :mod:`application.battery.eol_study`.

Batches of a fixed size are also drawn at random from a larger set of cells, which turns one set of 40 cells into many
batches of the size of a laboratory test and shows how much a conclusion depends on which cells happened to be tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from application.battery import baseline, eol_study


def stops_by_failures(lives: np.ndarray, shares: tuple[float, ...]) -> dict[float, float]:
    """The cycle at which each share of the cells has failed.

    A share of 0 is the cycle just before the first failure, so that no cell has failed. Otherwise the stop is the life
    of the ``ceil(share * n)``-th shortest cell, at which at least that many cells have failed.

    Args:
        lives: Observed lives of the cells of a batch, in cycles.
        shares: Shares of failed cells, each between 0 and 1.

    Returns:
        The stop of each share.

    Raises:
        ValueError: If a share is outside [0, 1] or there are no lives.
    """
    lives = np.sort(np.asarray(lives, float))
    if lives.size == 0:
        raise ValueError("at least one life is needed")
    if any(not 0.0 <= share <= 1.0 for share in shares):
        raise ValueError("shares must lie in [0, 1]")
    stops = {}
    for share in shares:
        failed = int(np.ceil(share * lives.size - 1e-9))
        stops[share] = float(lives[0] - 1.0) if failed == 0 else float(lives[min(failed, lives.size) - 1])
    return stops


def references(
    frame: pd.DataFrame,
    table: pd.DataFrame,
    stops: dict[float, float],
    window: int = 100,
    seed: int = 0,
    level: float = 0.9,
    tau: float = 0.1,
    draws: int = 2000,
) -> pd.DataFrame:
    """Score the proven life and the straight line on the running cells of a batch at each stop.

    Args:
        frame: Rows with ``cell``, ``cycle`` and ``soh`` in percent for every cell, at every cycle.
        table: One row for each cell with ``cell``, ``CellType`` and ``eol``, the observed life.
        stops: The stop of each share, from :func:`stops_by_failures`.
        window: Number of cycles before the stop that the line uses.
        seed: Seed of the draws of the line.
        level: Coverage of the central interval.
        tau: Quantile of the rated life.
        draws: Draws of the line for each cell.

    Returns:
        The scores of every running cell at every stop, with ``method``, ``stop``, ``share`` and the number of
        ``failed`` cells, as in :func:`application.battery.eol_study.score_predictions`. Stops with no running cell
        give no rows.
    """
    rows = []
    for share, stop in stops.items():
        line, _ = baseline.line_draws(frame, table, stop, window=window, draws=draws, seed=seed)
        proven = baseline.proven_life(table, stop)
        failed = int((table["eol"] <= stop).sum())
        for method, predictions in (("Line", line), ("Proven", proven)):
            if predictions.shape[1] == 0:
                continue
            scored = eol_study.score_predictions(predictions, table, level, tau)
            rows.append(scored.assign(method=method, stop=stop, share=share, failed=failed))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def by_group(
    frame: pd.DataFrame,
    table: pd.DataFrame,
    shares: tuple[float, ...],
    group: str = "CellType",
    window: int = 100,
    seed: int = 0,
    draws: int = 1000,
) -> pd.DataFrame:
    """Score the references on each group of cells as one batch, with the stops of the share of cells failed in it.

    Args:
        frame: Rows with ``cell``, ``cycle`` and ``soh`` for every cell.
        table: One row for each cell with ``cell``, ``eol`` and the column ``group``.
        shares: Shares of failed cells at which each group is stopped.
        group: Column whose groups are the batches, such as the physical batch of the laboratory.
        window: Number of cycles of the line.
        seed: Seed of the draws of the line.
        draws: Draws of the line for each cell.

    Returns:
        The output of :func:`references` for every group, with ``group``.
    """
    scores = []
    for name, members in table.groupby(group, sort=True):
        stops = stops_by_failures(members["eol"].to_numpy(), shares)
        part = frame[frame["cell"].isin(members["cell"])]
        scores.append(references(part, members, stops, window, seed, draws=draws).assign(group=name))
    return pd.concat(scores, ignore_index=True)


def random_batches(
    frame: pd.DataFrame,
    table: pd.DataFrame,
    size: int,
    repeats: int,
    shares: tuple[float, ...],
    window: int = 100,
    seed: int = 0,
    group: str = "CellType",
    draws: int = 1000,
) -> pd.DataFrame:
    """Score the references on many random batches of ``size`` cells drawn from within each group of cells.

    Args:
        frame: Rows with ``cell``, ``cycle`` and ``soh`` for every cell.
        table: One row for each cell with ``cell``, ``eol`` and the column ``group``.
        size: Number of cells in a batch.
        repeats: Number of random batches for each group.
        shares: Shares of failed cells at which the batch is stopped.
        window: Number of cycles of the line.
        seed: Seed of the generator.
        group: Column whose groups the cells are drawn from, such as the physical batch of the laboratory.
        draws: Draws of the line for each cell.

    Returns:
        The output of :func:`references` for every batch, with ``batch`` (an integer) and ``group``.

    Raises:
        ValueError: If a group has fewer than ``size`` cells.
    """
    generator = np.random.default_rng(seed)
    out = []
    counter = 0
    for name, members in table.groupby(group, sort=True):
        if len(members) < size:
            raise ValueError("every group needs at least `size` cells")
        for _ in range(repeats):
            chosen = members.iloc[generator.choice(len(members), size=size, replace=False)]
            part = frame[frame["cell"].isin(chosen["cell"])]
            stops = stops_by_failures(chosen["eol"].to_numpy(), shares)
            scored = references(part, chosen, stops, window, int(generator.integers(1 << 30)), draws=draws)
            if len(scored):
                out.append(scored.assign(batch=counter, group=name))
            counter += 1
    return pd.concat(out, ignore_index=True)


def skill_by_share(scores: pd.DataFrame, reference: str = "Proven", method: str = "Line") -> pd.DataFrame:
    """The share of the reference loss that a method removes, pooled over the running cells at each share failed.

    The losses are summed before the ratio is taken, so that a batch with many running cells counts for more than one
    with few, which is what the total loss of a manufacturer is.

    Args:
        scores: The output of :func:`references` or :func:`random_batches`, with ``share``, ``method``, ``pinball``.
        reference: The method that the other is compared with.
        method: The method whose skill is measured.

    Returns:
        One row for each share with ``cells`` (running cells pooled), ``reference`` and ``method`` (their mean loss),
        and ``skill``, one minus the ratio of the summed losses.
    """
    both = scores[scores["method"].isin([reference, method])]
    totals = both.pivot_table(index="share", columns="method", values="pinball", aggfunc=["sum", "count"])
    out = pd.DataFrame(
        {
            "cells": totals[("count", reference)],
            "reference": totals[("sum", reference)] / totals[("count", reference)],
            "method": totals[("sum", method)] / totals[("count", method)],
            "skill": 1.0 - totals[("sum", method)] / totals[("sum", reference)],
        }
    )
    return out.reset_index()


def batch_skills(scores: pd.DataFrame, reference: str = "Proven", method: str = "Line") -> pd.DataFrame:
    """The skill of a method in each random batch at each share failed, and its spread over the batches.

    Args:
        scores: The output of :func:`random_batches`, with ``batch``, ``share``, ``method`` and ``pinball``.
        reference: The method that the other is compared with.
        method: The method whose skill is measured.

    Returns:
        One row for each share with ``batches`` (those with a running cell), the ``median`` skill, its ``lower`` and
        ``upper`` quartiles and ``better``, the share of batches in which the method has a positive skill.
    """
    both = scores[scores["method"].isin([reference, method])]
    totals = both.pivot_table(index=["batch", "share"], columns="method", values="pinball", aggfunc="sum").dropna()
    skill = (1.0 - totals[method] / totals[reference]).rename("skill").reset_index()
    grouped = skill.groupby("share")["skill"]
    return pd.DataFrame(
        {
            "batches": grouped.size(),
            "median": grouped.median(),
            "lower": grouped.quantile(0.25),
            "upper": grouped.quantile(0.75),
            "better": grouped.apply(lambda values: float((values > 0).mean())),
        }
    ).reset_index()


def case_summary(scores: pd.DataFrame, reference: str = "Proven", method: str = "Line") -> pd.DataFrame:
    """How often a method beats the reference for a single running cell, and how often its median is too long.

    Args:
        scores: The output of :func:`references`, with ``cell``, ``share``, ``method``, ``pinball`` and ``error``.
        reference: The method that the other is compared with.
        method: The method that is summarised.

    Returns:
        One row for each share with ``cases`` (cells at that stop), ``better`` (the share of cases in which ``method``
        has the smaller loss) and ``too_long`` (the share in which its median lies above the observed life).
    """
    keys = ["group", "cell", "share"] if "group" in scores else ["cell", "share"]
    wide = scores[scores["method"].isin([reference, method])].pivot_table(
        index=keys, columns="method", values=["pinball", "error"]
    )
    wide = wide.dropna()
    frame = pd.DataFrame(
        {
            "better": (wide[("pinball", method)] < wide[("pinball", reference)]).astype(float),
            "too_long": (wide[("error", method)] > 0).astype(float),
        }
    )
    out = frame.groupby("share").agg(cases=("better", "size"), better=("better", "mean"), too_long=("too_long", "mean"))
    return out.reset_index()
