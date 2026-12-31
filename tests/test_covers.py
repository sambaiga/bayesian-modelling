import numpy as np
import pandas as pd
import pytest

from application.diagrams import covers


def texts(fig) -> list[str]:
    return [t.get_text() for t in fig.axes[0].texts]


def test_the_planting_day_card_is_1200_by_630_and_names_the_two_best_days_and_their_gap():
    days = np.arange(1, 93, dtype=float)
    positive = 23.0 + 0.002 * (days - 56) ** 2
    negative = 26.0 + 0.001 * (days - 70) ** 2
    fig = covers.plant_days(days, positive, negative, record_day=60.0, onset_day=89.0, season=2025)
    assert tuple(fig.get_size_inches() * 100) == (1200.0, 630.0)  # saved at 100 dpi
    labels = texts(fig)
    assert "Day 56" in labels and "Day 70" in labels and "14 days later" in labels
    assert "Record alone: day 60" in labels and "Onset in 2025: day 89" in labels


def test_the_planting_day_card_refuses_a_curve_of_the_wrong_length():
    with pytest.raises(ValueError, match="one value for each day"):
        covers.plant_days(np.arange(1, 93), np.zeros(10), np.zeros(92), 60.0, 89.0, 2025)


def season(year: int, onset: float, model_day: float, model_loss: float) -> dict:
    return {
        "season": year,
        "index": -0.5,
        "onset": onset,
        "record_day": 60.0,
        "record_loss": 30.0,
        "model_day": model_day,
        "model_loss": model_loss,
    }


def test_the_season_card_prints_the_plans_and_losses_of_each_season():
    fig = covers.two_seasons([season(2020, 57.0, 68.0, 11.0), season(2025, 89.0, 70.0, 30.0)])
    labels = texts(fig)
    assert "Model: day 68, loss 11" in labels and "Model: day 70, loss 30" in labels
    assert labels.count("Record: day 60, loss 30") == 2 and "Onset: day 89" in labels and "2025" in labels


def test_the_season_card_shows_one_to_three_seasons():
    with pytest.raises(ValueError, match="one to three"):
        covers.two_seasons([])
    with pytest.raises(ValueError, match="one to three"):
        covers.two_seasons([season(2000, 50.0, 50.0, 5.0)] * 4)


def lives() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell": [f"A{n}" for n in range(4)] + [f"B{n}" for n in range(5)],
            "chemistry": ["A"] * 4 + ["B"] * 5,
            "eol": [530.0, 560.0, 600.0, 650.0, 640.0, 690.0, 710.0, 820.0, 1460.0],
        }
    )


def test_the_early_stop_card_counts_the_lives_seen_and_the_cells_running_from_the_data():
    fig = covers.early_stop(lives(), 700.0)
    labels = texts(fig)
    assert tuple(fig.get_size_inches() * 100) == (1200.0, 630.0)
    assert "6 lives seen" in labels and "3 cells still running" in labels and "Test stops at 700 cycles" in labels
    assert "A" in labels and "B" in labels


def test_the_early_stop_card_needs_lives_on_both_sides_of_the_stop():
    with pytest.raises(ValueError, match="separate"):
        covers.early_stop(lives(), 2000.0)
    with pytest.raises(ValueError, match="separate"):
        covers.early_stop(lives(), 100.0)
    with pytest.raises(ValueError, match="at least one"):
        covers.early_stop(lives().iloc[0:0], 700.0)
