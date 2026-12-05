"""How many groups: the populations, rules and studies of the post on choosing the number of groups without labels.

The computations are those of :mod:`milia.cluster` (the validity sweep, the diversity-weighted Borda rank, the minimum
group size and the calibrated check against structureless data). This module only fixes the populations and the rules of
the post and counts the results, so that a notebook cell calls one function and every number of the text comes from it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from milia import make
from milia.cluster import selection, validation
from milia.data import prep, profiles, synthetic
import numpy as np
import pandas as pd

PATTERNS = ("evening", "morning", "daytime", "night")
PLANTED = len(PATTERNS)
CANDIDATES = range(2, 9)
SINGLE = {
    "Silhouette": "silhouette",
    "Calinski-Harabasz": "calinski",
    "Davies-Bouldin": "davies",
    "Majority vote": "consensus",
    "Inertia elbow": "elbow",
}


@dataclass(frozen=True)
class Population:
    """The peak-normalised mean days of a synthetic population and the pattern of each meter.

    Attributes:
        shapes: One row per kept meter, the mean day divided by its peak.
        truth: The planted pattern of each row, ``-1`` for a meter without a daily routine.
    """

    shapes: np.ndarray
    truth: np.ndarray


def population(seed: int, noise: float = 0.3, households: int = 120, irregular: int = 4) -> Population:
    """A population of households on four daily patterns, a few meters without routine and one vacant meter.

    The vacant meter reads a constant and is removed by the pruning step, as a flat profile would be in practice.

    Args:
        seed: Seed of the draw.
        noise: Multiplicative noise of the readings.
        households: Households that follow one of the four patterns.
        irregular: Meters with gamma-distributed readings and no daily routine.

    Returns:
        The kept profiles and their planted labels.
    """
    made = synthetic.generate(
        meters=households,
        days=7,
        steps=48,
        archetypes=PATTERNS,
        noise=noise,
        seed=seed,
        peak=1.5,
        spread=0.5,
        irregular=irregular,
        vacant=1,
    )
    kept = prep.prune(prep.validate(made.pivot), tol=1e-6)
    truth = made.labels[made.pivot.columns.get_indexer(kept.columns)]
    return Population(shapes=np.asarray(profiles.shape(kept)), truth=np.asarray(truth))


def choices(sweep: pd.DataFrame, minimum: int | None = None) -> dict[str, int]:
    """The number of groups each rule of the post chooses from one sweep.

    The single-index rules, the equal-weight Borda count and the diversity-weighted Borda count. The inertia elbow has
    no group size to constrain, so it appears only when ``minimum`` is omitted.

    Args:
        sweep: Table of :func:`milia.cluster.validation.sweep` with the resampling checks.
        minimum: Smallest admissible group; every candidate when omitted.

    Returns:
        Rule name to the chosen number of groups.
    """
    chosen = {
        name: int(selection.recommend(sweep, rule, minimum=minimum))
        for name, rule in SINGLE.items()
        if minimum is None or rule != "elbow"
    }
    chosen["Equal-weight Borda"] = int(selection.borda(sweep, minimum=minimum, diversity=False).index[0])
    chosen["Weighted Borda"] = int(selection.borda(sweep, minimum=minimum).index[0])
    return chosen


def study(
    seeds: Iterable[int],
    noises: Sequence[float] = (0.3, 1.0),
    minima: Sequence[int | None] = (None, 9),
    bootstrap: int = 50,
) -> pd.DataFrame:
    """The choice of every rule on many populations, at each noise level and minimum group size.

    Args:
        seeds: Seeds of the populations.
        noises: Noise levels.
        minima: Minimum group sizes, ``None`` for no minimum.
        bootstrap: Bootstrap resamples of the stability check.

    Returns:
        One row per noise, seed, minimum (0 for none) and rule, with the chosen ``k``.
    """
    rows = []
    for noise in noises:
        for seed in seeds:
            sweep = validation.sweep(
                population(seed, noise).shapes, CANDIDATES, resampling=True, bootstrap=bootstrap, jobs=1
            )
            for minimum in minima:
                rows += [
                    {"noise": noise, "seed": seed, "minimum": minimum or 0, "rule": rule, "k": k}
                    for rule, k in choices(sweep, minimum).items()
                ]
    return pd.DataFrame(rows)


def recovery(results: pd.DataFrame, planted: int = PLANTED) -> pd.DataFrame:
    """The number of populations in which each rule recovers the planted number of groups.

    Args:
        results: Table of :func:`study`.
        planted: The planted number of groups.

    Returns:
        One row per rule and noise, with the count ``none`` without a minimum and ``minimum`` with the largest minimum
        studied (missing for a rule that has no minimum), and the number of ``populations``.
    """
    hits = results.assign(hit=results["k"].eq(planted))
    largest = hits["minimum"].max()
    counts = hits.groupby(["rule", "noise", "minimum"])["hit"].sum().unstack("minimum")
    table = pd.DataFrame(
        {
            "none": counts[0] if 0 in counts.columns else np.nan,
            "minimum": counts[largest] if largest else np.nan,
            "populations": hits.groupby(["rule", "noise"])["seed"].nunique(),
        }
    )
    return table.reset_index()


def against_chance(sweep: pd.DataFrame, calibrated: pd.DataFrame, minimum: int | None = None) -> pd.DataFrame:
    """The weighted Borda score and the excess over structureless data for each number of groups.

    Args:
        sweep: Table of :func:`milia.cluster.validation.sweep` with the resampling checks.
        calibrated: Table of :func:`milia.cluster.stability.calibrated` over some of the same candidates.
        minimum: Smallest admissible group of the rank.

    Returns:
        One row per candidate in both tables, with ``score`` (weighted Borda), ``excess`` (mean over the three checks),
        ``rank`` (true for the rank's choice) and ``largest`` (true for the candidate of largest excess).

    Raises:
        ValueError: If the rank's choice was not checked against chance.
    """
    ranked = selection.borda(sweep, minimum=minimum)
    if int(ranked.index[0]) not in set(calibrated["k"]):
        raise ValueError(f"the rank chooses {int(ranked.index[0])}, which the calibrated table does not hold")
    frame = (
        calibrated.set_index("k")[["excess"]]
        .join(ranked[["weighted"]].rename(columns={"weighted": "score"}), how="inner")
        .reset_index()
    )
    frame["rank"] = frame["k"].eq(int(ranked.index[0]))
    frame["largest"] = frame["k"].eq(int(frame.loc[frame["excess"].idxmax(), "k"]))
    return frame


def scores(sweep: pd.DataFrame, minimum: int) -> pd.DataFrame:
    """The weighted Borda score of every candidate, and which candidates a minimum group size admits.

    The weights of the rank are computed over every candidate (see :func:`milia.cluster.selection.borda`), so the score
    of a candidate does not change when the minimum removes others.

    Args:
        sweep: Table of :func:`milia.cluster.validation.sweep`.
        minimum: Smallest admissible group.

    Returns:
        One row per candidate in order of ``k``, with ``score``, ``smallest``, ``admissible``, ``top`` (the choice
        without a minimum) and ``chosen`` (the choice with it).
    """
    ranked = selection.borda(sweep)
    constrained = selection.borda(sweep, minimum=minimum)
    frame = ranked[["weighted"]].rename(columns={"weighted": "score"}).sort_index().reset_index()
    frame["smallest"] = frame["k"].map(sweep.set_index("k")["smallest"]).astype(int)
    frame["admissible"] = frame["smallest"].ge(minimum)
    frame["top"] = frame["k"].eq(int(ranked.index[0]))
    frame["chosen"] = frame["k"].eq(int(constrained.index[0]))
    return frame


def stored(path: Path, compute: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """A table read from its file, or computed and written there when the file does not exist yet.

    The sweeps and the study take minutes, so the notebook of the post computes each once and reads it afterwards.

    Args:
        path: CSV file of the table.
        compute: Computes the table when the file is missing.

    Returns:
        The table, as read back from the file, so that a first run and a later run return the same values.
    """
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        compute().to_csv(path, index=False)
    return pd.read_csv(path)


def composition(people: Population, k: int, seed: int = 0) -> pd.DataFrame:
    """The planted pattern of the meters in each group of a k-means partition.

    Args:
        people: The population.
        k: Number of groups.
        seed: Seed of k-means.

    Returns:
        One row per group, largest first, one column per planted pattern and ``none`` for the meters without a routine,
        holding meter counts.
    """
    labels = np.asarray(make("clusterer", "kmeans", n_clusters=k, random_state=seed).fit_predict(people.shapes))
    names = np.array([PATTERNS[t] if t >= 0 else "none" for t in people.truth])
    table = pd.crosstab(labels, names).reindex(columns=[*PATTERNS, "none"], fill_value=0)
    table = table.loc[table.sum(axis=1).sort_values(ascending=False, kind="stable").index]
    table.index = pd.RangeIndex(1, len(table) + 1, name="group")
    table.columns.name = None
    return table
