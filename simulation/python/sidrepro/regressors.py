"""The nine regressors of the paper's Table 3 and their hyperparameter search spaces.

The paper names the estimators (Table 3) and the search procedure
(RandomizedSearchCV, 5 folds, "ten iterations", 100 iterations; Section 3.4) but
gives no search spaces or seeds. The spaces below, the seeds, and the reading of
"five folds and ten iterations" as RepeatedKFold(n_splits=5, n_repeats=10) were
taken from the authors' public notebooks (github.com/prj-phcp/sklearn-sid,
Volve-Dataset/IntegratedMISO.EXPORT.W1.ipynb, cells "models_ml", "parameters",
"rkf"), read on 2026-10-22. They are transcribed here as configuration; the code
around them is our own.
"""
from __future__ import annotations

import itertools

from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

ESTIMATOR_SEED = 85   # random_state of stochastic estimators and of RandomizedSearchCV
CV_SEED = 71          # random_state of RepeatedKFold

MODEL_NAMES = ["LinReg", "PolyReg", "SVM", "KNN", "DecisionTree",
               "RandomForest", "GradientBoosting", "ExtraTrees", "MLP"]

_tree = {
    "max_depth": stats.randint(1, 20),
    "min_samples_split": stats.randint(2, 20),
    "min_samples_leaf": stats.randint(1, 20),
    "max_features": stats.uniform(),
    "max_leaf_nodes": stats.randint(10, 150),
}
_layers = [s for r in range(1, 5) for s in itertools.product([20, 40, 60, 80, 100], repeat=r)]


def make(name: str, seed: int = ESTIMATOR_SEED):
    """Return (unfitted estimator, parameter distributions) for a Table-3 model.

    seed: random_state of the stochastic estimators (default: the authors' 85; the journal
    phase J varies it, see reports/2026-12-03-journal-experiment-plan.md)."""
    rs = seed
    if name == "LinReg":        # ARX
        return LinearRegression(), {"positive": [True, False]}
    if name == "PolyReg":       # NARX, degree-2 polynomial
        return (Pipeline([("Poly", PolynomialFeatures(degree=2)), ("Reg", LinearRegression())]),
                {"Reg__positive": [True, False]})
    if name == "SVM":
        return SVR(max_iter=-1), {
            "C": stats.loguniform(1e-3, 1e3),
            "kernel": ["poly", "rbf", "sigmoid", "linear"],
            "degree": stats.randint(2, 6),
            "gamma": stats.loguniform(1e-4, 1e0),
        }
    if name == "KNN":
        return KNeighborsRegressor(), {"n_neighbors": stats.randint(1, 100),
                                       "weights": ["uniform", "distance"]}
    if name == "DecisionTree":
        return DecisionTreeRegressor(random_state=rs), {
            "splitter": ["best", "random"], **_tree, "max_depth": stats.randint(5, 20)}
    if name == "RandomForest":
        return RandomForestRegressor(random_state=rs), {"n_estimators": stats.randint(5, 100), **_tree}
    if name == "GradientBoosting":
        return GradientBoostingRegressor(random_state=rs), {
            "n_estimators": stats.randint(5, 100),
            "loss": ["squared_error", "absolute_error", "huber", "quantile"],
            "learning_rate": stats.loguniform(1e-5, 1e1),
            "criterion": ["friedman_mse", "squared_error"],
            "subsample": stats.uniform(),
            **_tree,
        }
    if name == "ExtraTrees":
        return ExtraTreesRegressor(random_state=rs), {
            "n_estimators": stats.randint(5, 100),
            "criterion": ["squared_error", "absolute_error"],
            **_tree,
        }
    if name == "MLP":
        return MLPRegressor(random_state=rs), {
            "activation": ["relu"],
            "early_stopping": [True, False],
            "alpha": stats.loguniform(1e-4, 1e0),
            "hidden_layer_sizes": _layers,
            "max_iter": [10000],
            "batch_size": [16, 32, 64, 128, 256],
            "solver": ["adam"],
            "tol": stats.loguniform(1e-7, 1e-1),
        }
    raise ValueError(f"unknown model {name!r}")
