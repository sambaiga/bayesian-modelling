"""Climate data for the agriculture series: the large-scale indices, seasonal rainfall totals and their forecast.

Layers, lower to higher: ``indices`` (parsing and averaging of the monthly indices, no model), ``seasons`` (daily rain
to seasonal totals, no model), then the model and its evaluation. Nothing here reads a file by itself except the
loaders that say so.
"""
