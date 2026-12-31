import h5py
import numpy as np
import pandas as pd
import pytest

from application.battery import severson


def cell(name: str, batch: int, capacity: np.ndarray, life: float) -> pd.DataFrame:
    cycle = np.arange(1, capacity.size + 1)
    return pd.DataFrame(
        {"cell": name, "batch": batch, "cycle": cycle, "qdischarge": capacity, "cycle_life": life, "policy": "x"}
    )


def test_observed_lives_keeps_a_record_that_runs_past_the_crossing():
    capacity = np.linspace(1.08, 0.80, 100)  # crosses 0.88 and goes on
    frame = cell("b1c0", 1, capacity, life=float(np.argmax(capacity <= 0.88) + 1))
    table, soh, excluded = severson.observed_lives(frame)
    assert table["eol"].tolist() == [frame["cycle_life"].iloc[0]] and excluded == []
    assert soh["soh"].iloc[0] == pytest.approx(100 * 1.08 / 1.1) and table["CellType"].tolist() == ["1"]


def test_observed_lives_keeps_a_record_that_ends_one_cycle_before_the_crossing():
    capacity = np.linspace(1.08, 0.8803, 99)  # the last capacity is just above 0.88
    table, _, excluded = severson.observed_lives(cell("b2c1", 2, capacity, life=100.0))
    assert table["cell"].tolist() == ["b2c1"] and excluded == []


def test_observed_lives_excludes_a_record_that_stops_far_above_the_threshold_and_a_cell_without_a_life():
    frame = pd.concat(
        [
            cell("b1c8", 1, np.linspace(1.08, 0.97, 80), life=81.0),  # ends one cycle before life but at 0.97 Ah
            cell("b3c9", 3, np.linspace(1.08, 0.94, 200), life=np.nan),
            cell("b3c0", 3, np.linspace(1.08, 0.8803, 99), life=100.0),
        ]
    )
    table, soh, excluded = severson.observed_lives(frame)
    assert excluded == ["b1c8", "b3c9"] and table["cell"].tolist() == ["b3c0"]
    assert set(soh["cell"]) == {"b3c0"}


def test_a_capacity_dip_in_the_first_cycle_is_not_a_crossing():
    capacity = np.linspace(1.08, 0.95, 50)
    capacity[0] = 0.5  # a bad first reading
    _, _, excluded = severson.observed_lives(cell("b1c5", 1, capacity, life=51.0))
    assert excluded == ["b1c5"]  # the record stops at 0.95 Ah and the dip is ignored


def test_reduce_batch_reads_the_summary_arrays_of_every_cell(tmp_path):
    path = tmp_path / "batch.mat"
    with h5py.File(path, "w") as file:
        group = file.create_group("batch")
        refs = {
            name: group.create_dataset(name, (2, 1), dtype=h5py.ref_dtype)
            for name in ("summary", "cycle_life", "policy_readable")
        }
        for index, (life, capacity) in enumerate(((120.0, [1.05, 1.0, 0.9]), (np.nan, [1.06, 1.05, 1.04]))):
            data = file.create_group(f"cell{index}")
            for name, values in (("cycle", [1, 2, 3]), ("QDischarge", capacity), ("IR", [0.01, 0.02, 0.03])):
                data.create_dataset(name, data=np.array([values], float))  # one row, one value for each cycle
            refs["summary"][index, 0] = data.ref
            refs["cycle_life"][index, 0] = file.create_dataset(f"life{index}", data=np.array([[life]])).ref
            text = np.frombuffer("6C-3C".encode("utf-16-le"), dtype=np.uint8)
            refs["policy_readable"][index, 0] = file.create_dataset(f"policy{index}", data=text).ref
    out = severson.reduce_batch(path, 3)
    assert out["cell"].unique().tolist() == ["b3c0", "b3c1"] and len(out) == 6
    assert out[out["cell"] == "b3c0"]["qdischarge"].tolist() == [1.05, 1.0, 0.9]
    assert out["cycle_life"].iloc[0] == 120.0 and np.isnan(out["cycle_life"].iloc[-1])
    assert out["policy"].iloc[0] == "6C-3C"
