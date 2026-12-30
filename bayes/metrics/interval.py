"""The interval score and the coverage of prediction intervals, which the regression evaluation reports."""

import numpy as np
from sklearn.utils.validation import check_consistent_length


def interval_score(true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    r"""Mean interval score, a proper score for a central interval with nominal coverage ``1 - alpha``.

    For each observation the score is the width of the interval, plus ``2 / alpha`` times the distance by which the
    observation lies outside it. The mean over observations is proper, whereas the median is not: the median of the
    scores can be lowered by an interval that is too narrow for the tail of observations (Gneiting and Raftery, 2007).

    Args:
        true: Observed values.
        lower: Lower bounds of the intervals.
        upper: Upper bounds of the intervals.
        alpha: Significance level; the interval has nominal coverage ``1 - alpha``.

    Returns:
        The mean interval score, in the unit of the observations; smaller is better.

    Raises:
        ValueError: If ``alpha`` is not in (0, 1) or the arrays differ in length.

    Examples:
        >>> interval_score(np.array([1.0, 5.0]), np.array([0.0, 0.0]), np.array([2.0, 2.0]), alpha=0.1)
        32.0
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1 (exclusive), got {alpha}")
    true, lower, upper = (np.asarray(values, dtype=float) for values in (true, lower, upper))
    check_consistent_length(true, lower, upper)
    penalty = (2.0 / alpha) * (np.maximum(lower - true, 0.0) + np.maximum(true - upper, 0.0))
    return float(np.mean(upper - lower + penalty))


def interval_coverage(true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    r"""Calculate the coverage proportion of prediction intervals.

    The coverage is:
    $$
    Coverage = \\frac{1}{n} \\sum_{i=1}^{n} \\mathbb{1}(lower_i \\leq true_i \\leq upper_i)
    $$
    where \( \\mathbb{1} \) is the indicator function (1 if true, 0 otherwise), and
      \( n \) is the number of observations.

    Args:
        true (np.ndarray): True values.
        lower (np.ndarray): Lower bounds of the prediction intervals.
        upper (np.ndarray): Upper bounds of the prediction intervals.

    Returns:
        float: Proportion of true values within the intervals (0 to 1).

    Examples:
        >>> true = np.array([10, 15, 20, 25, 30])
        >>> lower = np.array([8, 14, 18, 22, 28])
        >>> upper = np.array([12, 16, 22, 28, 32])
        >>> coverage = interval_coverage(true, lower, upper)
        >>> print(f"Coverage: {coverage:.2f}")
    """
    coverage = ((true >= lower) & (true <= upper)).mean()
    return coverage
