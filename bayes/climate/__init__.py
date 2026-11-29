"""Climate data for the agriculture series: the large-scale indices, seasonal rainfall totals and their forecast.

Layers, lower to higher: ``indices`` and ``gauges`` (parsing and averaging, no model and no network), ``seasons`` (daily
rain to seasonal totals), ``onset`` (daily rain to the onset of the rains and its censoring), ``model`` and
``onset_model`` (the Bayesian regressions), ``decision`` (the planting decision), ``forecast`` and ``checks``
(leave-one-season-out evaluation and its diagnostics) and ``load`` (everything that reads a file or the network).
"""

from bayes.climate import (
    checks,
    decision,
    forecast,
    gauges,
    indices,
    load,
    model,
    onset,
    onset_model,
    seasons,
)

__all__ = [
    "checks",
    "decision",
    "forecast",
    "gauges",
    "indices",
    "load",
    "model",
    "onset",
    "onset_model",
    "seasons",
]
