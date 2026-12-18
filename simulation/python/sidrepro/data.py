"""Data handling for well 15/9-F-1 C of the Equinor Volve production dataset.

Paper references: Section 2 (well), Table 1 (variables), Table 2 (input sets),
Section 3.2 (70/30 chronological split, [0, 1] scaling fit on train data),
Fig. 2 ("Removal of initial static period").
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_XLSX = REPO_ROOT / "simulation" / "data" / "Volve production data.xlsx"
SHEET = "Daily Production Data"
WELL = "15/9-F-1 C"

OUTPUT = "BORE_LIQ_VOL"  # not a column of the file; reconstructed as oil + water
# Table 2 of the paper. The wellhead-temperature column is AVG_WHT_P in the
# data file (Table 1 of the paper misspells it as AVG_WHP_T).
INPUT_SETS = {
    "SISO": ["AVG_CHOKE_SIZE_P"],
    "MISO": [
        "AVG_DOWNHOLE_PRESSURE",
        "AVG_WHP_P",
        "AVG_CHOKE_SIZE_P",
        "AVG_WHT_P",
        "AVG_DOWNHOLE_TEMPERATURE",
    ],
}

# Length of the removed initial static period, in daily samples. The paper does
# not state it; 28 is the value used in the authors' public notebooks
# (github.com/prj-phcp/sklearn-sid, Volve-Dataset/Integrated*.ipynb,
# `data_case.iloc[28:, :]`), adopted so that our record matches theirs (718 days).
STATIC_PERIOD = 28
TRAIN_FRACTION = 0.7


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def authors_csv_volume(v: pd.Series) -> pd.Series:
    """Daily volume as it enters the authors' pipeline (diagnostic emulation, not a correction).

    The authors' copy of the data (sklearn-sid, Volve-Dataset/data/Volve_production_data.csv)
    stores volumes rounded to whole Sm3 with '.' as thousands separator ("1.166" = 1166),
    and is read with decimal=',' only, so every value >= 1000 becomes value/1000.
    This reproduces that parsing from the xlsx; verification/check_implementation.py
    compares it against the authors' CSV when that file is available.
    """
    r = np.floor(v + 0.5)  # the CSV rounds halves up (726.5 -> "727"); volumes are >= 0
    return r.where(r < 1000, r / 1000)


# Decimals printed for the input columns in the authors' CSV copy (checked on all
# 746 rows of the well, 2026-10-23: every value has exactly this many decimals).
AUTHORS_CSV_DECIMALS = {
    "AVG_CHOKE_SIZE_P": 5,
    "AVG_DOWNHOLE_PRESSURE": 3,
    "AVG_WHP_P": 3,
    "AVG_WHT_P": 3,
    "AVG_DOWNHOLE_TEMPERATURE": 3,
}


def authors_csv_input(v: pd.Series, decimals: int) -> pd.Series:
    """Input column as it enters the authors' pipeline (diagnostic emulation, not a correction).

    The authors' CSV prints the inputs rounded half up to AUTHORS_CSV_DECIMALS and their
    data-treatment notebook (Volve-Dataset/Tratamento01.ipynb) reads it with decimal=','.
    Rounding the xlsx this way reproduces the CSV values of all 746 rows of the well
    (2026-10-23; half-to-even rounding does not: 13 mismatches).
    """
    s = 10.0 ** decimals
    return np.floor(v * s + 0.5) / s


def load_well(xlsx: Path = DEFAULT_XLSX, target: str = "correct", inputs: str = "correct") -> pd.DataFrame:
    """All daily rows of well 15/9-F-1 C, in date order, with BORE_LIQ_VOL added.

    target="correct": BORE_LIQ_VOL = BORE_OIL_VOL + BORE_WAT_VOL (paper Table 1 definition).
    target="authors_csv": the same sum after the authors' CSV parsing (see authors_csv_volume).
    inputs="correct": input columns at the xlsx precision.
    inputs="authors_csv": input columns rounded as in the authors' CSV (see authors_csv_input).
    """
    df = pd.read_excel(xlsx, sheet_name=SHEET)
    well = df[df["NPD_WELL_BORE_NAME"] == WELL].sort_values("DATEPRD").reset_index(drop=True)
    if target == "correct":
        well[OUTPUT] = well["BORE_OIL_VOL"] + well["BORE_WAT_VOL"]
    elif target == "authors_csv":
        well[OUTPUT] = authors_csv_volume(well["BORE_OIL_VOL"]) + authors_csv_volume(well["BORE_WAT_VOL"])
    else:
        raise ValueError(f"unknown target mode {target!r}")
    if inputs == "authors_csv":
        for col, d in AUTHORS_CSV_DECIMALS.items():
            well[col] = authors_csv_input(well[col], d)
    elif inputs != "correct":
        raise ValueError(f"unknown inputs mode {inputs!r}")
    return well


@dataclass
class Dataset:
    """Raw and [0, 1]-scaled input/output arrays for one input set."""

    inputs: list[str]
    dates: np.ndarray       # (N,) datetime64
    u_raw: np.ndarray       # (N, m) physical units
    y_raw: np.ndarray       # (N,)  Sm3/d
    u: np.ndarray           # (N, m) scaled with train min/max
    y: np.ndarray           # (N,)  scaled with train min/max
    n_train: int
    u_min: np.ndarray
    u_max: np.ndarray
    y_min: float
    y_max: float

    def y_to_physical(self, y_scaled: np.ndarray) -> np.ndarray:
        return y_scaled * (self.y_max - self.y_min) + self.y_min


def build_dataset(input_set: str, well: pd.DataFrame | None = None,
                  static_period: int = STATIC_PERIOD,
                  train_fraction: float = TRAIN_FRACTION) -> Dataset:
    """Static-period removal -> drop incomplete rows -> chronological split -> min-max scaling.

    The "total dataset" of the paper is the whole retained record (train + test);
    the training set is its first `train_fraction` share.
    """
    if well is None:
        well = load_well()
    inputs = INPUT_SETS[input_set]
    rec = well.iloc[static_period:][["DATEPRD", *inputs, OUTPUT]].dropna()
    u_raw = rec[inputs].to_numpy(dtype=float)
    y_raw = rec[OUTPUT].to_numpy(dtype=float)
    n_train = int(len(rec) * train_fraction)

    # Min-max scaling fit on the training block only (paper Section 3.2).
    u_min, u_max = u_raw[:n_train].min(axis=0), u_raw[:n_train].max(axis=0)
    y_min, y_max = y_raw[:n_train].min(), y_raw[:n_train].max()
    u = (u_raw - u_min) / (u_max - u_min)
    y = (y_raw - y_min) / (y_max - y_min)
    return Dataset(inputs, rec["DATEPRD"].to_numpy(), u_raw, y_raw, u, y, n_train,
                   u_min, u_max, float(y_min), float(y_max))
