"""Reproduction of Paulo, Pereira & Ayala (2024), IFAC-PapersOnLine 58(15):538-543.

Reproduction implementation. Modules:
    data        -- Volve loading, target reconstruction, static-period cut, split, scaling
    narx        -- lag (regression) matrix, one-step-ahead and free-run simulation
    regressors  -- the nine scikit-learn regressors of the paper's Table 3 and their search spaces
    metrics     -- R2 (paper Eq. 4) and RMSE
"""
