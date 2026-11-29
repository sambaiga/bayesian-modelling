"""Climate data for the agriculture series: the large-scale indices, seasonal rainfall totals and their forecast.

Layers, lower to higher: ``indices`` and ``gauges`` (parsing and averaging, no model and no network), ``seasons`` (daily
rain to seasonal totals), ``model`` (the Bayesian regression), ``forecast`` and ``checks`` (leave-one-season-out
evaluation and its diagnostics) and ``load`` (everything that reads a file or the network).
"""

from bayes.climate import checks, forecast, gauges, indices, load, model, seasons

__all__ = ["checks", "forecast", "gauges", "indices", "load", "model", "seasons"]
