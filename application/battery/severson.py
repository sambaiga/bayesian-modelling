"""The Severson cells: 140 lithium iron phosphate cells cycled under fast charging, reduced to a per-cycle table.

The data of Severson et al. (Nature Energy, 2019) are three MATLAB files, one for each batch of cells, that are several
gigabytes each. A reader downloads them from the project page of the Toyota Research Institute and Stanford,
``https://data.matr.io``, and :func:`reduce_batch` keeps only the discharge capacity of every cycle, which is a few
hundred kilobytes for a batch. The files carry the terms of that page and are not redistributed here.

A cell has an *observed life* when its record shows the cycle at which the discharge capacity first falls to 80% of the
nominal 1.1 Ah. A record can show it in two ways: it runs past the crossing, or it ends one cycle before it, at a
capacity just above the threshold. A cell whose record ends well above the threshold has not failed and is not used,
because its stored ``cycle_life`` is the length of its record and not a life.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

NOMINAL = 1.1  # Ah, the nominal capacity of the cells
THRESHOLD = 0.8  # share of the nominal capacity that defines the end of life
FILES = {  # file identifiers on https://data.matr.io/1/api/v1/file/<id>/download
    1: (
        "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
        "5c86c0b5fa2ede00015ddf66",  # pragma: allowlist secret
        3025320241,
    ),
    2: (
        "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
        "5c86bf13fa2ede00015ddd82",  # pragma: allowlist secret
        2007331155,
    ),
    3: (
        "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
        "5c86bd64fa2ede00015ddbb2",  # pragma: allowlist secret
        3236690412,
    ),
}


def reduce_batch(path: Path, batch: int) -> pd.DataFrame:
    """Read one batch file and keep the discharge capacity of every cycle of every cell.

    Args:
        path: The MATLAB file of the batch, an HDF5 file.
        batch: The number of the batch, 1 to 3, which names the cells ``b<batch>c<index>``.

    Returns:
        One row for each cell and cycle with ``cell``, ``batch``, ``cycle``, ``qdischarge`` (Ah), ``ir`` (ohm),
        ``cycle_life`` as stored in the file (``NaN`` for a cell that did not reach the threshold) and ``policy``.
    """
    rows = []
    with h5py.File(path, "r") as file:
        group = file["batch"]
        for index in range(group["summary"].shape[0]):
            summary = file[group["summary"][index, 0]]
            cycle, capacity, resistance = (
                np.hstack(summary[name][0, :].tolist()).ravel() for name in ("cycle", "QDischarge", "IR")
            )
            life = np.ravel(file[group["cycle_life"][index, 0]][()])
            policy = file[group["policy_readable"][index, 0]][()].tobytes()[::2].decode("ascii", "ignore")
            rows.append(
                pd.DataFrame(
                    {
                        "cell": f"b{batch}c{index}",
                        "batch": batch,
                        "cycle": cycle.astype(int),
                        "qdischarge": capacity,
                        "ir": resistance,
                        "cycle_life": float(life[0]) if life.size else np.nan,
                        "policy": policy,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def observed_lives(frame: pd.DataFrame, tolerance: float = 0.005) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """The cells whose record shows the cycle at which they fell to 80% of the nominal capacity.

    A cell is kept when its stored ``cycle_life`` equals the first cycle from the second on at which the capacity is at
    or below the threshold, or when its record ends one cycle before ``cycle_life`` with a last capacity within
    ``tolerance`` above the threshold. Every other cell is returned in the list of the excluded.

    Args:
        frame: The output of :func:`reduce_batch` for every batch, with ``cell``, ``batch``, ``cycle``, ``qdischarge``
            and ``cycle_life``.
        tolerance: How far above the threshold, in Ah, the last capacity of a record that ends at the crossing may lie.

    Returns:
        The table of the kept cells with ``cell``, ``CellType`` (the batch, as text) and ``eol``; the frame of their
        cycles with ``cell``, ``cycle`` and ``soh``, the state of health in percent of the nominal capacity; and the
        sorted names of the excluded cells.
    """
    limit = NOMINAL * THRESHOLD
    ordered = frame.sort_values(["cell", "cycle"])
    grouped = ordered.groupby("cell", sort=True)
    life = grouped["cycle_life"].first()
    last_cycle = grouped["cycle"].max()
    last_capacity = grouped["qdischarge"].last()
    crossed = ordered[(ordered["cycle"] >= 2) & (ordered["qdischarge"] <= limit)].groupby("cell")["cycle"].min()
    recorded = crossed.reindex(life.index) == life
    truncated = (life == last_cycle + 1) & (last_capacity <= limit + tolerance)
    kept = life.index[(recorded | truncated).to_numpy()]
    table = pd.DataFrame(
        {
            "cell": kept,
            "CellType": grouped["batch"].first().loc[kept].astype(str).to_numpy(),
            "eol": life.loc[kept].to_numpy(),
        }
    )
    cycles = ordered[ordered["cell"].isin(kept)]
    soh = pd.DataFrame(
        {"cell": cycles["cell"], "cycle": cycles["cycle"], "soh": 100.0 * cycles["qdischarge"] / NOMINAL}
    )
    return table.reset_index(drop=True), soh.reset_index(drop=True), sorted(set(life.index) - set(kept))
