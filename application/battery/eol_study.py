"""Predict the end of life of the cells that are still running when a test is stopped, with two methods.

A manufacturer stops the test of a batch at a chosen cycle. The cells that have crossed the threshold have a known
end of life, and the cells that have not are the ones to predict. Two methods use what the test recorded up to the stop:

* the Weibull model of the lifetimes, which sees only the cycle of each crossing and the cells that have not crossed
  as censored records, and so knows nothing of a running cell beyond its chemistry and that it is still in service;
* the power-law path of the loss, which sees every measurement up to the stop and predicts the cycle at which the path
  of each running cell crosses.

Both give draws of the end of life of each running cell, conditioned on the cell being in service at the stop. Two
references from :mod:`application.battery.baseline` are scored beside them: the proven life, which is the stop itself,
and a straight line through the last cycles before the stop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from application.battery import baseline, censoring, degradation, hierarchical as hier, survival


def weibull_fit(
    table: pd.DataFrame,
    stop: float,
    cache: Path,
    config: dict,
    seed: int = 0,
    shape_prior: tuple[float, float] = (2.0, 0.5),
):
    """The Weibull model fitted to the records of a test that stops at a cycle, read from the cache when it is there.

    Args:
        table: The output of :func:`application.battery.survival.end_of_life`.
        stop: The cycle at which the test stops.
        cache: Folder of the stored fits.
        config: ``draws``, ``tune``, ``chains`` and optionally ``target_accept`` of the sampler.
        seed: Seed of the sampler, added to the stop.
        shape_prior: Median and log standard deviation of the prior of the shape; a stored fit of a prior other than the
            default has the prior in its file name.

    Returns:
        The inference data of the fit.
    """
    model = survival.weibull_model(survival.truncate(table, stop), shape_prior=shape_prior)
    tag = "" if shape_prior == (2.0, 0.5) else f"-shape{shape_prior[0]:g}-{shape_prior[1]:g}"
    return hier.sample(model, cache / f"weibull-{int(stop)}{tag}.nc", seed=seed + int(stop), **config)


def weibull_b10(idata, p: float = 0.1, scale: float = survival.CYCLE_SCALE) -> pd.DataFrame:
    """Posterior draws of the life that a share ``p`` of the cells of each chemistry fall short of.

    This is the life that a manufacturer quotes for a batch of the chemistry, the B10 life for ``p`` of 0.1, and not a
    prediction for one running cell.

    Args:
        idata: A fit of :func:`application.battery.survival.weibull_model`.
        p: Share of failures that defines the life.
        scale: Number of cycles in one unit of the model.

    Returns:
        One column for each chemistry and one row for each posterior draw, in cycles.
    """
    alpha = idata.posterior["alpha"].stack(s=("chain", "draw")).to_numpy()
    beta = idata.posterior["beta_chem"].stack(s=("chain", "draw"))
    return pd.DataFrame(
        {
            str(c): censoring.weibull_quantile(alpha, beta.sel(chemistry=c).to_numpy() * scale, p)
            for c in beta["chemistry"].to_numpy()
        }
    )


def quote_under_priors(
    table: pd.DataFrame,
    stops: tuple[float, ...],
    priors: dict[str, tuple[float, float]],
    cache: Path,
    config: dict,
    seed: int = 0,
    p: float = 0.1,
    level: float = 0.9,
) -> pd.DataFrame:
    """The quoted life of each chemistry at each stop under each prior of the Weibull shape.

    Args:
        table: The output of :func:`application.battery.survival.end_of_life`.
        stops: The cycles at which the test stops.
        priors: The median and log standard deviation of the shape prior, by name.
        cache: Folder of the stored fits.
        config: ``draws``, ``tune``, ``chains`` and optionally ``target_accept`` of the sampler.
        seed: Seed of the samplers.
        p: Share of failures that defines the life.
        level: Coverage of the central interval.

    Returns:
        One row for each stop, prior and chemistry with ``lower``, ``median`` and ``upper`` of the life.
    """
    margin = (1.0 - level) / 2.0
    rows = []
    for stop in stops:
        for name, prior in priors.items():
            draws = weibull_b10(weibull_fit(table, stop, cache, config, seed, shape_prior=prior), p)
            lower, median, upper = (draws.quantile(q) for q in (margin, 0.5, 1.0 - margin))
            rows += [
                {"stop": stop, "prior": name, "chemistry": c, "lower": lower[c], "median": median[c], "upper": upper[c]}
                for c in draws.columns
            ]
    return pd.DataFrame(rows)


def observed_quantile(table: pd.DataFrame, p: float = 0.1) -> dict[str, float]:
    """The ``p`` quantile of the observed lives of each chemistry, in cycles, with ``linear`` interpolation.

    Args:
        table: The output of :func:`application.battery.survival.end_of_life`.
        p: Share of failures.

    Returns:
        The quantile by chemistry.
    """
    return {str(c): float(g["eol"].quantile(p)) for c, g in table.groupby("CellType", sort=False)}


def path_fit(frame: pd.DataFrame, stop: float, cache: Path, config: dict, seed: int = 0):
    """The path model fitted to the measurements up to a stop, read from the cache when it is there.

    Args:
        frame: Rows with ``cell``, ``CellType``, ``cycle`` and ``soh`` for every cell.
        stop: The cycle at which the test stops.
        cache: Folder of the stored fits.
        config: ``draws``, ``tune``, ``chains`` and optionally ``target_accept`` of the sampler.
        seed: Seed of the sampler, added to the stop.

    Returns:
        The inference data of the fit.
    """
    model = degradation.path_model(frame[frame["cycle"] <= stop])
    return hier.sample(model, cache / f"path-{int(stop)}.nc", seed=seed + int(stop), **config)


def weibull_predictions(
    table: pd.DataFrame, stop: float, cache: Path, config: dict, seed: int = 0, draws: int = 4000
) -> pd.DataFrame:
    """Draws of the end of life of the running cells from the Weibull model fitted to the records at a stop.

    Args:
        table: The output of :func:`application.battery.survival.end_of_life`.
        stop: The cycle at which the test stops.
        cache: Folder of the stored fits.
        config: ``draws``, ``tune`` and ``chains`` of the sampler.
        seed: Seed of the sampler and of the conditional draws.
        draws: Number of predictive draws for each cell.

    Returns:
        A frame with one column for each running cell and ``draws`` rows, all above ``stop``; empty of columns when no
        cell is running.
    """
    records = survival.truncate(table, stop)
    idata = weibull_fit(table, stop, cache, config, seed)
    alpha = idata.posterior["alpha"].stack(s=("chain", "draw")).to_numpy()
    beta = idata.posterior["beta_chem"].stack(s=("chain", "draw"))
    generator = np.random.default_rng(seed)
    pick = generator.integers(0, alpha.size, size=draws)
    running = records.loc[~records["event"] & (records["eol"] > stop)]
    columns = {}
    for cell, chemistry in zip(running["cell"], running["CellType"], strict=True):
        scale = beta.sel(chemistry=chemistry).to_numpy()[pick] * survival.CYCLE_SCALE
        columns[cell] = survival.weibull_conditional_draws(alpha[pick], scale, stop, generator)
    return pd.DataFrame(columns)


def path_predictions(
    frame: pd.DataFrame, table: pd.DataFrame, stop: float, cache: Path, config: dict, seed: int = 0, loss: float = 20.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draws of the end of life of the running cells from the path model fitted to the measurements up to a stop.

    The draws at or below the stop are dropped, because the cell is known to have been in service then; the share
    dropped is reported, since a large share means that the path disagrees with what was seen.

    Args:
        frame: Rows with ``cell``, ``CellType``, ``cycle`` and ``soh`` for every cell.
        table: The output of :func:`application.battery.survival.end_of_life`.
        stop: The cycle at which the test stops.
        cache: Folder of the stored fits.
        config: ``draws``, ``tune`` and ``chains`` of the sampler.
        seed: Seed of the sampler.
        loss: The loss in points of state of health that defines the end of life.

    Returns:
        The draws, one column for each running cell, and a frame with ``cell`` and ``dropped``, the share of draws at or
        below the stop.
    """
    idata = path_fit(frame, stop, cache, config, seed)
    crossings = degradation.cell_crossings(idata, loss)
    running = table.loc[table["eol"] > stop, "cell"].tolist()
    columns, dropped = {}, []
    for cell in running:
        values = crossings[cell].to_numpy()
        kept = values[values > stop]
        dropped.append({"cell": cell, "dropped": 1.0 - kept.size / values.size})
        columns[cell] = kept
    longest = max((len(values) for values in columns.values()), default=0)
    padded = {
        cell: np.pad(values, (0, longest - len(values)), constant_values=np.nan) for cell, values in columns.items()
    }
    return pd.DataFrame(padded), pd.DataFrame(dropped).reindex(columns=["cell", "dropped"])


def score_predictions(
    predictions: pd.DataFrame, table: pd.DataFrame, level: float = 0.9, tau: float = 0.1
) -> pd.DataFrame:
    """Score the draws of each running cell against its observed end of life.

    Args:
        predictions: Draws, one column for each cell; ``NaN`` marks padding.
        table: The output of :func:`application.battery.survival.end_of_life`.
        level: Coverage of the central interval.
        tau: Quantile of the rated life.

    Returns:
        One row for each cell with the chemistry, the observed ``eol`` and the scores of
        :func:`application.battery.survival.interval_and_pinball`.
    """
    actual = table.set_index("cell")
    rows = []
    for cell in predictions.columns:
        draws = predictions[cell].dropna().to_numpy()
        scores = survival.interval_and_pinball(draws, float(actual.loc[cell, "eol"]), level, tau)
        rows.append(
            {"cell": cell, "CellType": actual.loc[cell, "CellType"], "eol": float(actual.loc[cell, "eol"]), **scores}
        )
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Average the scores of the running cells for each method and stop.

    Args:
        scores: Rows from :func:`score_predictions` with ``method`` and ``stop`` added.

    Returns:
        One row for each stop and method with ``cells`` (the number of running cells), ``median_error`` (the median
        absolute error of the median prediction, in cycles), ``bias`` (the mean signed error), ``coverage`` (the share
        of intervals that hold the end of life), ``interval`` (the mean interval score), ``pinball`` (the mean
        loss of the rated life) and ``total`` (its sum over the running cells, which compares stops).
    """
    scored = scores.assign(absolute=scores["error"].abs())
    return (
        scored.groupby(["stop", "method"], sort=True)
        .agg(
            cells=("cell", "size"),
            median_error=("absolute", "median"),
            bias=("error", "mean"),
            coverage=("covered", "mean"),
            interval=("interval", "mean"),
            pinball=("pinball", "mean"),
            total=("pinball", "sum"),
        )
        .reset_index()
    )


def skill(summary: pd.DataFrame, reference: str = "Proven", value: str = "pinball") -> pd.DataFrame:
    """The share of the reference loss that each method removes at each stop, ``1 - loss / loss of the reference``.

    A skill of 0 is the reference, 1 is a loss of zero and a negative value is worse than the reference.

    Args:
        summary: The output of :func:`summarise`.
        reference: The method that the others are compared with.
        value: The column of the loss.

    Returns:
        The rows of ``summary`` without the reference, with ``skill``.

    Raises:
        ValueError: If a stop has no row for the reference or the reference loss is zero.
    """
    base = summary[summary["method"] == reference].set_index("stop")[value]
    if set(summary["stop"]) - set(base.index) or (base == 0).any():
        raise ValueError("every stop needs a reference with a loss above zero")
    others = summary[summary["method"] != reference].copy()
    others["skill"] = 1.0 - others[value] / others["stop"].map(base)
    return others.reset_index(drop=True)


def testing_gain(
    summary: pd.DataFrame, reference: str = "Proven", method: str = "Line", from_stop: float = 600
) -> pd.DataFrame:
    """The fall in the total loss of the rating for each cell-cycle that the test runs on, step by step.

    The rating is the ``reference`` at the stops before ``from_stop`` and ``method`` from it, the rule that the
    skill of the methods supports. The saving of a step is the fall in the total loss divided by the cell-cycles of
    the step, the running cells at its start times its length.

    Args:
        summary: The output of :func:`summarise`, with the two methods at every stop.
        reference: The method that rates before ``from_stop``.
        method: The method that rates from ``from_stop``.
        from_stop: First stop at which ``method`` is used.

    Returns:
        One row for each step with ``stop`` (its end), ``total`` (the loss at its end) and ``gain`` (the saving for each
        cell-cycle of testing).

    Raises:
        ValueError: If a stop lacks a row for one of the methods or fewer than two stops are given.
    """
    wide = summary[summary["method"].isin([reference, method])].pivot(
        index="stop", columns="method", values=["total", "cells"]
    )
    if wide.isna().any().any() or len(wide) < 2:
        raise ValueError("every stop needs both methods and there must be at least two stops")
    stops = wide.index.to_numpy(float)
    total = np.where(stops < from_stop, wide[("total", reference)], wide[("total", method)])
    running = wide[("cells", reference)].to_numpy(float)
    length = np.diff(stops)
    gain = (total[:-1] - total[1:]) / (running[:-1] * length)
    return pd.DataFrame({"stop": stops[1:], "total": total[1:], "gain": gain})


def run(
    frame: pd.DataFrame,
    table: pd.DataFrame,
    stops: tuple[float, ...],
    cache: Path,
    config: dict,
    seed: int = 0,
    level: float = 0.9,
    tau: float = 0.1,
    full: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit both methods at every stop and score their predictions of the cells that are still running.

    When ``full`` is given, the two references of :mod:`application.battery.baseline` are scored as well, as ``Line``
    and ``Proven``.

    Args:
        frame: Rows with ``cell``, ``CellType``, ``cycle`` and ``soh`` for the path model.
        table: The output of :func:`application.battery.survival.end_of_life`, from every cycle of every cell.
        stops: The cycles at which the test stops.
        cache: Folder of the stored fits.
        config: ``draws``, ``tune``, ``chains`` and optionally ``target_accept`` of the sampler.
        seed: Seed of the samplers and of the conditional draws.
        level: Coverage of the central interval.
        tau: Quantile of the rated life.
        full: Rows with ``cell``, ``cycle`` and ``soh`` at every cycle, for the straight line; the references are left
            out when it is ``None``.

    Returns:
        The scores of every running cell with ``method`` and ``stop``, and the share of the draws of the path and of the
        line that fell at or below the stop, with ``cell``, ``dropped``, ``method`` and ``stop``.
    """
    scores, dropped = [], []
    for stop in stops:
        weibull = weibull_predictions(table, stop, cache, config, seed)
        path, lost = path_predictions(frame, table, stop, cache, config, seed)
        methods = {"Weibull": weibull, "Path": path}
        dropped.append(lost.assign(stop=stop, method="Path"))
        if full is not None:
            line, line_lost = baseline.line_draws(full, table, stop, seed=seed)
            methods |= {"Line": line, "Proven": baseline.proven_life(table, stop)}
            dropped.append(line_lost.assign(stop=stop, method="Line"))
        for method, draws in methods.items():
            scores.append(score_predictions(draws, table, level, tau).assign(method=method, stop=stop))
    return pd.concat(scores, ignore_index=True), pd.concat(dropped, ignore_index=True)
