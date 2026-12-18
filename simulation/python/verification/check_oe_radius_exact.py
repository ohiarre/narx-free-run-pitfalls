"""Exact Schur-Cohn test at radius 0.995 of the stored run-31 OE-r denominators whose numpy pole
radius exceeds 0.995. Added 2026-12-06 after the methods review; result in run 31's record."""
import glob
from pathlib import Path
from fractions import Fraction
import numpy as np, pandas as pd
R = str(Path(__file__).resolve().parents[2] / "results" / "run-20261203-31-j2-oe")
df = pd.concat([pd.read_csv(f) for f in glob.glob(R + "/cells/*.csv")], ignore_index=True)
r = df[(df.variant == "OE-r") & (df.rho > 0.995)]
rr = Fraction(995, 1000)
def stable_inside(f, rad):
    # roots of z^n - sum f_j z^{n-j} inside |z|<rad  <=>  P(rad*w)/rad^n Schur stable in w
    n = len(f)
    p = [Fraction(1)] + [Fraction(-float(x)) / rad ** (j + 1) for j, x in enumerate(f)]
    while len(p) > 1:
        k = p[-1]
        if abs(k) >= 1:
            return False
        p = [(a - k * b) / (1 - k * k) for a, b in zip(p, p[::-1])][:-1]
    return True
out = 0; tot = 0
for _, x in r.iterrows():
    th = np.load(f"{R}/theta/{x.well}_f{x.fold}_{x.config}_lag{x.lag}_r{int(x.restart)}.npy")
    tot += 1
    out += not stable_inside(th[: int(x.lag)], rr)
print("fits with numpy rho>0.995:", tot, " not inside |z|<0.995 exactly:", out)
