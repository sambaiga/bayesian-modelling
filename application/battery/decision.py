"""The value of the end-of-life probabilities of each strategy to an operator who retires above a cost-loss ratio.

The expense and the relative economic value are those of :mod:`twiga.core.metrics.decision` (Murphy, 1977; Richardson,
2000); this module only groups the scored cycles by strategy and by the number of cycles seen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from twiga.core.metrics.decision import cost_loss_expense, relative_economic_value_curve


def value_frame(
    windows: pd.DataFrame, ratios: np.ndarray, threshold: float, reference_rate: float | None = None
) -> pd.DataFrame:
    """The mean expense and the relative economic value of every strategy for each number of cycles seen.

    Args:
        windows: Scored cycles with ``strategy``, ``cycles_seen``, ``soh`` and ``p_below``.
        ratios: Cost-loss ratios, each between 0 and 1.
        threshold: End-of-life state of health in percent; a cycle with a state of health below it is an event.
        reference_rate: Share of events in the training cycles. Climatology, the decision taken without the forecast,
            acts always when this rate exceeds the cost-loss ratio and never otherwise. Without it the rate of the
            scored cycles is used, which is known only afterwards and favours the reference.

    Returns:
        Rows with ``strategy``, ``cycles_seen``, ``ratio``, ``expense`` and ``value``, the expense in units of the loss
        and per cycle.
    """
    ratios = np.asarray(ratios, dtype=float)
    parts = []
    for (strategy, seen), rows in windows.groupby(["strategy", "cycles_seen"], sort=False):  # ty: ignore[not-iterable]
        probability = rows["p_below"].to_numpy()
        event = (rows["soh"] < threshold).to_numpy()
        parts.append(
            pd.DataFrame(
                {
                    "ratio": ratios,
                    "expense": cost_loss_expense(probability, event, ratios) / len(rows),
                    "value": relative_economic_value_curve(probability, event, ratios, reference_rate)[1],
                    "strategy": strategy,
                    "cycles_seen": seen,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)[["strategy", "cycles_seen", "ratio", "expense", "value"]]
