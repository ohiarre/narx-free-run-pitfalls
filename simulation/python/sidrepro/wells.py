"""Multi-well records and blocked chronological train/validation/test folds (journal phase J).

Design fixed in reports/2026-12-03-journal-experiment-plan.md before any model was fitted.

Record of a well
    The longest run of consecutive calendar days on which the five MISO inputs are finite,
    the downhole pressure gauge reports a positive value, and oil and water volumes are finite.
    For 15/9-F-1 C the record is the case-study (reproduction) record itself: 2014-05-05 (28-day
    static period removed) to 2016-04-21, 718 days. Amendment 2026-12-06 (plan section 10): runs
    30-38 used the general rule from the case-study start, which also dropped the last day
    (2016-04-21, downhole pressure 0) and gave 717 days; from run 39 on the record equals the
    reproduction's, checked against data.build_dataset.
    Target: BORE_OIL_VOL + BORE_WAT_VOL (the paper-as-written target; no D1 emulation).

Folds (rolling origin, three per well)
    With N the record length and the cut points c(x) = floor(x * N):
        fold 1: train [0, c(.40)), validation [c(.40), c(.55)), test [c(.55), c(.70))
        fold 2: train [0, c(.55)), validation [c(.55), c(.70)), test [c(.70), c(.85))
        fold 3: train [0, c(.70)), validation [c(.70), c(.85)), test [c(.85), N)
    Min-max scaling to [0, 1] uses the training block of the fold only.

Evaluation of a block [s, e)
    Free-run simulation started at s with measured initial conditions y[s-n:s] (outputs that
    precede the block) and inputs u[s-n:e]; R2 and RMSE over the block samples only. For the
    training block (s = 0) the n initial samples are inside the block and are excluded.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data

WELLS = ["15/9-F-1 C", "15/9-F-11", "15/9-F-14", "15/9-F-15 D"]
SHORT = {"15/9-F-1 C": "F1C", "15/9-F-11": "F11", "15/9-F-14": "F14", "15/9-F-15 D": "F15D"}
MISO_COLS = data.INPUT_SETS["MISO"]
MIN_RECORD = 500
CASE_STUDY_START = {"15/9-F-1 C": pd.Timestamp("2014-05-05")}
CASE_STUDY_END = {"15/9-F-1 C": pd.Timestamp("2016-04-21")}   # amendment 2026-12-06, from run 39
FOLD_CUTS = {1: (0.40, 0.55, 0.70), 2: (0.55, 0.70, 0.85), 3: (0.70, 0.85, 1.00)}


def load_all(xlsx=data.DEFAULT_XLSX) -> pd.DataFrame:
    return pd.read_excel(xlsx, sheet_name=data.SHEET)


def well_record(df: pd.DataFrame, well: str) -> pd.DataFrame:
    """Longest valid run of consecutive days for one well (see module docstring)."""
    g = df[df["NPD_WELL_BORE_NAME"] == well].sort_values("DATEPRD").reset_index(drop=True)
    if well in CASE_STUDY_END:
        # The reproduction's record (amendment 2026-12-06): fixed window, checked for completeness.
        rec = g[(g["DATEPRD"] >= CASE_STUDY_START[well]) & (g["DATEPRD"] <= CASE_STUDY_END[well])].copy()
        assert (rec["DATEPRD"].diff().dt.days.iloc[1:] == 1).all(), "case-study window not consecutive"
        assert rec[MISO_COLS + ["BORE_OIL_VOL", "BORE_WAT_VOL"]].notna().all().all(), "case-study window incomplete"
        rec[data.OUTPUT] = rec["BORE_OIL_VOL"] + rec["BORE_WAT_VOL"]
        return rec.reset_index(drop=True)
    ok =(g[MISO_COLS].notna().all(axis=1) & (g["AVG_DOWNHOLE_PRESSURE"] > 0)
          & g["BORE_OIL_VOL"].notna() & g["BORE_WAT_VOL"].notna()).to_numpy()
    consecutive = (g["DATEPRD"].diff().dt.days == 1).to_numpy()
    best, start = (0, 0, 0), None
    for i in range(len(g) + 1):
        valid = i < len(g) and ok[i]
        if valid and start is not None and not consecutive[i]:
            best = max(best, (i - start, start, i))
            start = i
        elif valid and start is None:
            start = i
        elif not valid and start is not None:
            best = max(best, (i - start, start, i))
            start = None
    _, a, b = best
    rec = g.iloc[a:b].copy()
    if well in CASE_STUDY_START:
        rec = rec[rec["DATEPRD"] >= CASE_STUDY_START[well]]
    rec[data.OUTPUT] = rec["BORE_OIL_VOL"] + rec["BORE_WAT_VOL"]
    return rec.reset_index(drop=True)


def fold_bounds(N: int, fold: int) -> tuple[int, int, int]:
    """(end of train, end of validation, end of test) sample indices."""
    a, b, c = FOLD_CUTS[fold]
    return int(np.floor(a * N)), int(np.floor(b * N)), (N if c == 1.0 else int(np.floor(c * N)))


@dataclass
class Fold:
    well: str
    fold: int
    input_set: str
    dates: np.ndarray
    u_raw: np.ndarray
    y_raw: np.ndarray
    u: np.ndarray           # scaled on this fold's training block
    y: np.ndarray
    t_end: int              # train = [0, t_end)
    v_end: int              # validation = [t_end, v_end)
    e_end: int              # test = [v_end, e_end)
    y_min: float
    y_max: float

    def block(self, name: str) -> tuple[int, int]:
        return {"train": (0, self.t_end), "val": (self.t_end, self.v_end), "test": (self.v_end, self.e_end)}[name]

    def y_to_physical(self, ys: np.ndarray) -> np.ndarray:
        return ys * (self.y_max - self.y_min) + self.y_min


def make_fold(rec: pd.DataFrame, well: str, fold: int, input_set: str) -> Fold:
    cols = data.INPUT_SETS[input_set]
    u_raw = rec[cols].to_numpy(float)
    y_raw = rec[data.OUTPUT].to_numpy(float)
    t, v, e = fold_bounds(len(rec), fold)
    umin, umax = u_raw[:t].min(axis=0), u_raw[:t].max(axis=0)
    urng = np.where(umax > umin, umax - umin, 1.0)
    ymin, ymax = y_raw[:t].min(), y_raw[:t].max()
    return Fold(well, fold, input_set, rec["DATEPRD"].to_numpy(), u_raw, y_raw,
                (u_raw - umin) / urng, (y_raw - ymin) / (ymax - ymin), t, v, e, float(ymin), float(ymax))


def block_slice(f: Fold, name: str, n: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """(u, y) to simulate block `name` with lag n, and the slice of the result that is scored.

    The returned y contains measured outputs; a free-run simulator only uses its first n
    entries (the initial conditions), all of which precede the block except for the training
    block, where the first n block samples serve as initial conditions and are not scored.
    """
    s, e = f.block(name)
    a = max(s - n, 0)
    lo = n if s == 0 else s - a  # index (within the slice) of the first scored sample
    return f.u[a:e], f.y[a:e], lo, e - a
