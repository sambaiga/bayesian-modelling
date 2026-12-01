"""Small helpers that let the package run on ArviZ 0.x and on ArviZ 1.x.

ArviZ 1.0 replaced ``InferenceData`` by an ``xarray.DataTree``. A group such as ``idata.posterior`` is then a tree node
and not a ``Dataset``, ``az.InferenceData`` is only a name for the tree, the pointwise scores of ``az.loo`` are called
``elpd_i``, and ``az.compare`` has no ``ic`` argument, renames its columns and rounds its table. These helpers hide the
difference so that the models, the notebooks and the figures of the series read the same on both.
"""

from __future__ import annotations

from typing import Any

import arviz as az
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import xarray as xr


def dataset(idata: Any, group: str = "posterior") -> xr.Dataset:
    """One group of a fit as an ``xarray.Dataset``, whatever the version of ArviZ.

    Args:
        idata: Inference data of a fit.
        group: Name of the group, such as ``"posterior"`` or ``"prior"``.

    Returns:
        The group as a dataset, on which ``stack`` and the other dataset methods work.
    """
    node = getattr(idata, group)
    return getattr(node, "dataset", node)


def make(**groups: xr.Dataset) -> Any:
    """Inference data from named datasets, for tests and for summaries computed outside a sampler.

    Args:
        **groups: Datasets keyed by group name, such as ``posterior=...``.

    Returns:
        An ``InferenceData`` under ArviZ 0.x and a ``DataTree`` under ArviZ 1.x.
    """
    if int(az.__version__.split(".")[0]) < 1:
        constructor: Any = az.InferenceData  # the keyword groups are not in the stubs' signature
        return constructor(**groups)
    return xr.DataTree.from_dict(dict(groups))


def pointwise_elpd(result: Any) -> np.ndarray:
    """The leave-one-out score of each observation from the result of ``az.loo(..., pointwise=True)``.

    Args:
        result: The object that ``az.loo`` returned.

    Returns:
        One score per observation (``loo_i`` in ArviZ 0.x, ``elpd_i`` in 1.x).
    """
    scores = result.loo_i if hasattr(result, "loo_i") else result.elpd_i
    return np.asarray(scores, dtype=float).ravel()


def compare_loo(fits: dict[str, Any]) -> pd.DataFrame:
    """Leave-one-out comparison of fitted models, in the layout that the notebooks have always printed.

    Args:
        fits: Fits with the log likelihood stored, keyed by model name.

    Returns:
        One row per model, best first, with ``elpd_loo`` (expected log predictive density), ``p_loo`` (effective number
        of parameters), ``elpd_diff`` (how far the model falls behind the best, never negative) and ``dse`` (the
        standard error of that difference). The numbers are not rounded, whichever version of ArviZ computed them.
    """
    if int(az.__version__.split(".")[0]) < 1:
        legacy: dict[str, Any] = {"ic": "loo"}  # 0.x names the criterion; the 1.x signature has no such argument
        return pd.DataFrame(az.compare(fits, **legacy)[["elpd_loo", "p_loo", "elpd_diff", "dse"]])
    digits: dict[str, Any] = {"round_to": 6}  # 1.x rounds to the standard error unless told how many digits
    table = pd.DataFrame(az.compare(fits, **digits))
    return pd.DataFrame(
        {"elpd_loo": table["elpd"], "p_loo": table["p"], "elpd_diff": table["elpd_diff"].abs(), "dse": table["dse"]}
    )


def rank_histogram(draws: np.ndarray, bins: int = 20) -> pd.DataFrame:
    """Histogram of the ranks of the draws of each chain, the rank plot of Vehtari et al. (2021).

    The draws of all chains are ranked together. When the chains sample the same distribution, the ranks of each chain
    are uniform, so every bin holds about the same count; a chain that is stuck or drifting piles up in some bins.

    Args:
        draws: Array of shape (chains, draws) of one parameter.
        bins: Number of equal bins of the ranks.

    Returns:
        One row for each chain and bin with ``chain`` (from 1), ``bin`` (from 0), ``count`` and ``expected``, the count
        under uniform ranks.

    Raises:
        ValueError: If ``draws`` is not two-dimensional or ``bins`` is not positive.
    """
    values = np.asarray(draws, dtype=float)
    if values.ndim != 2 or bins <= 0:
        raise ValueError("draws must have shape (chains, draws) and bins must be positive")
    chains, length = values.shape
    ranks = rankdata(values.ravel(), method="average").reshape(chains, length)
    edges = np.linspace(0.5, chains * length + 0.5, bins + 1)
    counts = np.stack([np.histogram(chain, bins=edges)[0] for chain in ranks])
    return pd.DataFrame(
        {
            "chain": np.repeat(np.arange(1, chains + 1), bins),
            "bin": np.tile(np.arange(bins), chains),
            "count": counts.ravel(),
            "expected": length / bins,
        }
    )


def power_scaling(idata: Any, threshold: float = 0.05) -> dict[str, float | str]:
    """Sensitivity of a fit to its prior and to its likelihood by power-scaling (Kallioinen et al., 2024).

    The posterior is recomputed with the prior, and then with the likelihood, raised to powers just below and above one,
    by importance weights, and the change is summarised as a distance. When both sensitivities exceed ``threshold`` the
    prior and the data pull the posterior in different directions, which ArviZ reports as a potential prior-data
    conflict; a notable prior sensitivity alone means a strong prior or weak data.

    Args:
        idata: Inference data with the posterior, the log likelihood and the log prior (``pm.compute_log_likelihood``
            and ``pm.stats.compute_log_prior`` after sampling).
        threshold: Sensitivity above which a change is called notable.

    Returns:
        ``prior`` and ``likelihood`` sensitivity of the first parameter and the ``diagnosis`` text of ArviZ.
    """
    from arviz_stats import psense_summary  # imported here because only this check needs it

    table = psense_summary(idata, threshold=threshold)
    row = table.iloc[0]
    return {"prior": float(row["prior"]), "likelihood": float(row["likelihood"]), "diagnosis": str(row["diagnosis"])}
