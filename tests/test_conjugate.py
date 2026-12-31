import numpy as np
import pandas as pd
import pytest

from application.agriculture import onset_model
from bayes import conjugate


def planted(slope: float, noise: float, count: int = 40, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    x = generator.standard_normal(count)
    return x, slope * x + noise * generator.standard_normal(count)


def test_a_flat_prior_gives_the_least_squares_slope():
    x, y = planted(-0.2, 0.3)
    update = conjugate.slope_update(x, y, 0.0, 1e6)
    assert update.mean == pytest.approx(update.least_squares, abs=1e-6)
    assert update.prior_share < 1e-9


def test_the_posterior_matches_numerical_integration_over_a_grid():
    x, y = planted(-0.2, 0.3)
    update = conjugate.slope_update(x, y, -0.15, 0.15)
    grid = np.linspace(-1.5, 1.5, 200001)
    log_density = -((grid + 0.15) ** 2) / (2 * 0.15**2) - ((y[:, None] - grid[None, :] * x[:, None]) ** 2).sum(0) / (
        2 * update.noise**2
    )
    weight = np.exp(log_density - log_density.max())
    weight /= weight.sum()
    mean = float((grid * weight).sum())
    sd = float(np.sqrt(((grid - mean) ** 2 * weight).sum()))
    assert update.mean == pytest.approx(mean, abs=1e-5)
    assert update.sd == pytest.approx(sd, abs=1e-5)


def test_the_posterior_mean_lies_between_the_prior_and_the_data_and_the_prior_loses_share_with_more_data():
    x, y = planted(-0.2, 0.3, count=400)
    small = conjugate.slope_update(x[:20], y[:20], 0.3, 0.1)
    large = conjugate.slope_update(x, y, 0.3, 0.1)
    for update in (small, large):
        assert min(update.least_squares, 0.3) <= update.mean <= max(update.least_squares, 0.3)
    assert large.prior_share < small.prior_share
    assert small.lower < small.mean < small.upper


def test_a_wider_level_gives_a_wider_interval():
    x, y = planted(-0.2, 0.3)
    narrow = conjugate.slope_update(x, y, 0.0, 0.5, level=0.5)
    wide = conjugate.slope_update(x, y, 0.0, 0.5, level=0.95)
    assert wide.upper - wide.lower > narrow.upper - narrow.lower


@pytest.mark.parametrize(
    ("x", "y", "spread", "level", "message"),
    [
        ([1.0, 2.0], [1.0, 2.0], 1.0, 0.9, "at least three"),
        ([1.0, 2.0, 3.0], [1.0, 2.0], 1.0, 0.9, "same length"),
        ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0], 1.0, 0.9, "zero everywhere"),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], 0.0, 0.9, "spread"),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], 1.0, 1.0, "level"),
    ],
)
def test_invalid_input_is_refused(x, y, spread, level, message):
    with pytest.raises(ValueError, match=message):
        conjugate.slope_update(np.array(x), np.array(y), 0.0, spread, level)


def frame() -> pd.DataFrame:
    rows = []
    for region, level in (("A", 3.0), ("B", 4.0)):
        for season, dmi in enumerate([-1.0, -0.5, 0.0, 0.5, 1.0, 0.2], start=2000):
            event = not (region == "B" and season == 2005)
            rows.append(
                {
                    "region": region,
                    "season": season,
                    "dmi": dmi,
                    "event": event,
                    "time": float(np.exp(level - 0.2 * dmi * 2)),
                }
            )
    return pd.DataFrame(rows)


def test_confirmed_pairs_remove_the_level_of_each_region_and_the_seasons_without_an_onset():
    x, y = onset_model.confirmed_pairs(frame())
    assert len(x) == 11  # 12 region-seasons less the one without an onset
    assert x.mean() == pytest.approx(0.0, abs=1e-12)
    # the log time falls by 0.4 for each unit of the raw index, so the slope per standard deviation is exact
    slope = float(x @ y / (x @ x))
    scale = np.std(frame().drop_duplicates("season")["dmi"].to_numpy(float), ddof=1)  # as in standardise
    assert slope == pytest.approx(-0.4 * scale, rel=1e-9)


def test_confirmed_pairs_of_one_region_and_the_errors():
    x, _ = onset_model.confirmed_pairs(frame(), "B")
    assert len(x) == 5
    with pytest.raises(ValueError, match="not in the frame"):
        onset_model.confirmed_pairs(frame(), "C")
    with pytest.raises(ValueError, match="no confirmed onset"):
        onset_model.confirmed_pairs(frame().assign(event=False))
