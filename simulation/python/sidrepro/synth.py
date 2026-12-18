"""Synthetic true systems for the Q1 benchmarks S1/S2.

Design: reports/2026-12-08-q1-strengthening-plan.md, Sections S1.1-S1.4. Every number below is
fixed there; change it only with a dated amendment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

F = np.array([1.0, -1.5, 0.54])     # poles 0.9 and 0.6
B = np.array([0.02, 0.02])          # direct feedthrough b0 = 0.02; static gain B(1)/F(1) = 1
N = 800                             # record length (folds as in the J plan)
N_NEXT = int(np.floor(0.15 * N))    # 120: next block of fold 3
N_FRESH = 5_000                     # fresh record (stationary scenarios); plan Amendment 1 (was 20 000)
BURN = 500                          # discarded start-up samples of every generated record
PILOT_LEN = 100_000
DRIFT_REL = 0.02                    # random-walk step s.d. relative to s.d. of y0


@dataclass(frozen=True)
class Scenario:
    name: str
    system: str      # "L" linear, "W" Wiener
    noise: str       # "OE" output error, "EE" equation error
    snr: float       # var(y0) / var(v)
    drift: bool


SCENARIOS = [  # order fixes the scenario index s in the data seeds
    Scenario("L-OE", "L", "OE", 10.0, False),
    Scenario("L-EE", "L", "EE", 10.0, False),
    Scenario("W-OE", "W", "OE", 10.0, False),
    Scenario("L-OE-D", "L", "OE", 10.0, True),
    Scenario("W-OE-D", "W", "OE", 10.0, True),
    Scenario("L-OE-hi", "L", "OE", 3.0, False),
]
BY_NAME = {s.name: s for s in SCENARIOS}


def make_input(rng: np.random.Generator, length: int) -> np.ndarray:
    """Piecewise-constant levels U(0.2, 1), held 1 + Geom(0.1) samples; shut-ins of 1 + Geom(0.5)
    samples at u = 0 start independently with probability 0.02 per sample.

    "1 + Geom(p)" counts failures before the first success plus one, i.e. numpy's
    rng.geometric(p) (support 1, 2, ...; mean 1/p): durations have mean 10, shut-ins mean 2."""
    u = np.empty(length)
    k = 0
    while k < length:
        d = int(rng.geometric(0.1))
        u[k:k + d] = rng.uniform(0.2, 1.0)
        k += d
    shut = np.zeros(length, bool)
    starts = np.flatnonzero(rng.random(length) < 0.02)
    for s0 in starts:
        shut[s0:s0 + int(rng.geometric(0.5))] = True
    u[shut] = 0.0
    return u


def noise_free(system: str, u: np.ndarray) -> np.ndarray:
    x = lfilter(B, F, u)
    if system == "L":
        return x
    if system == "W":
        return 2.0 * x / (1.0 + x)
    raise ValueError(system)


def _h2_inv_f(m: int = 2000) -> float:
    """Sum of squared impulse-response coefficients of 1/F(q)."""
    imp = np.zeros(m)
    imp[0] = 1.0
    return float(np.sum(lfilter([1.0], F, imp) ** 2))


def scales(sc: Scenario) -> dict:
    """Noise and drift scales from a pilot record (seed 0), as fixed in the plan (S1.2)."""
    rng = np.random.default_rng(0)
    y0 = noise_free(sc.system, make_input(rng, PILOT_LEN + BURN))[BURN:]
    var_y0 = float(np.var(y0))
    var_v = var_y0 / sc.snr
    sig = np.sqrt(var_v) if sc.noise == "OE" else np.sqrt(var_v / _h2_inv_f())
    return {"var_y0": var_y0, "sigma_noise": float(sig),
            "sigma_drift": DRIFT_REL * np.sqrt(var_y0) if sc.drift else 0.0}


def generate(sc: Scenario, seed: int, length: int, sc_scales: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(u, y, y0) of one record; BURN start-up samples are generated and discarded."""
    rng = np.random.default_rng(seed)
    L = length + BURN
    u = make_input(rng, L)
    y0 = noise_free(sc.system, u)
    e = rng.standard_normal(L) * sc_scales["sigma_noise"]
    v = e if sc.noise == "OE" else lfilter([1.0], F, e)
    y = y0 + v
    if sc.drift:
        d = np.cumsum(rng.standard_normal(L) * sc_scales["sigma_drift"])
        d -= d[BURN - 1]  # d = 0 at the last discarded sample
        y = y + d
    return u[BURN:], y[BURN:], y0[BURN:]


def data_seed(s_index: int, replicate: int, fresh: bool = False) -> int:
    return 10_000 * s_index + replicate + (5000 if fresh else 0)
