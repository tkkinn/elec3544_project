#!/usr/bin/env python3
"""Model library for QD-Evolve candidate SPECs.

Candidates choose a model by name plus a parameter dict. Parameters are filtered
against an explicit whitelist per model so a stray key cannot crash a run; the
filtered keys are reported as warnings (fed to the refinement prompt).

Every estimator is deterministic (random_state=42) so an evaluated SPEC always
reproduces the same metrics.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import (ElasticNet, Lasso, LinearRegression,
                                  LogisticRegression, Ridge)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:  # optional
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:  # noqa: BLE001
    HAS_XGB = False

RNG = 42


class ModelError(ValueError):
    """A candidate SPEC names an unknown model or an invalid parameter."""


# name -> (factory, family label, whitelisted params)
REG_MODELS = {
    "hgb_quantile": (HistGradientBoostingRegressor, "boosting",
                     ["quantile", "max_iter", "learning_rate", "max_leaf_nodes",
                      "min_samples_leaf", "l2_regularization", "max_bins"]),
    "hgb_l2": (HistGradientBoostingRegressor, "boosting",
               ["max_iter", "learning_rate", "max_leaf_nodes",
                "min_samples_leaf", "l2_regularization", "max_bins"]),
    "hgb_absolute": (HistGradientBoostingRegressor, "boosting",
                     ["max_iter", "learning_rate", "max_leaf_nodes",
                      "min_samples_leaf", "l2_regularization", "max_bins"]),
    "hgb_poisson": (HistGradientBoostingRegressor, "boosting",
                    ["max_iter", "learning_rate", "max_leaf_nodes",
                     "min_samples_leaf", "l2_regularization", "max_bins"]),
    "random_forest": (RandomForestRegressor, "forest",
                      ["n_estimators", "max_depth", "min_samples_leaf",
                       "min_samples_split", "max_features", "bootstrap"]),
    "extra_trees": (ExtraTreesRegressor, "forest",
                    ["n_estimators", "max_depth", "min_samples_leaf",
                     "min_samples_split", "max_features"]),
    "gradient_boosting": (GradientBoostingRegressor, "boosting",
                          ["n_estimators", "learning_rate", "max_depth",
                           "min_samples_leaf", "subsample", "max_features"]),
    "decision_tree": (DecisionTreeRegressor, "tree",
                      ["max_depth", "min_samples_leaf", "min_samples_split",
                       "max_features"]),
    "ridge": (Ridge, "linear", ["alpha", "solver"]),
    "lasso": (Lasso, "linear", ["alpha", "max_iter"]),
    "elasticnet": (ElasticNet, "linear", ["alpha", "l1_ratio", "max_iter"]),
    "linear": (LinearRegression, "linear", ["fit_intercept"]),
    "knn": (KNeighborsRegressor, "kernel", ["n_neighbors", "weights", "p"]),
    "mlp": (MLPRegressor, "nn", ["hidden_layer_sizes", "alpha", "activation",
                                 "learning_rate_init", "max_iter"]),
    "svr": (SVR, "kernel", ["C", "epsilon", "gamma", "kernel"]),
}
CLF_MODELS = {
    "hgb": (HistGradientBoostingClassifier, "boosting",
            ["max_iter", "learning_rate", "max_leaf_nodes", "min_samples_leaf",
             "l2_regularization", "max_bins", "class_weight"]),
    "random_forest": (RandomForestClassifier, "forest",
                      ["n_estimators", "max_depth", "min_samples_leaf",
                       "min_samples_split", "max_features", "class_weight"]),
    "extra_trees": (ExtraTreesClassifier, "forest",
                    ["n_estimators", "max_depth", "min_samples_leaf",
                     "min_samples_split", "max_features", "class_weight"]),
    "gradient_boosting": (GradientBoostingClassifier, "boosting",
                          ["n_estimators", "learning_rate", "max_depth",
                           "min_samples_leaf", "subsample", "max_features"]),
    "decision_tree": (DecisionTreeClassifier, "tree",
                      ["max_depth", "min_samples_leaf", "min_samples_split",
                       "max_features", "class_weight"]),
    "logistic": (LogisticRegression, "linear",
                 ["C", "penalty", "solver", "max_iter", "class_weight"]),
    "knn": (KNeighborsClassifier, "kernel", ["n_neighbors", "weights", "p"]),
    "mlp": (MLPClassifier, "nn", ["hidden_layer_sizes", "alpha", "activation",
                                  "learning_rate_init", "max_iter"]),
}
if HAS_XGB:
    REG_MODELS["xgb"] = (XGBRegressor, "boosting",
                         ["n_estimators", "learning_rate", "max_depth",
                          "subsample", "colsample_bytree", "reg_lambda",
                          "min_child_weight"])
    CLF_MODELS["xgb"] = (XGBClassifier, "boosting",
                         ["n_estimators", "learning_rate", "max_depth",
                          "subsample", "colsample_bytree", "reg_lambda",
                          "min_child_weight"])

TARGETS = ("log1p", "sqrt", "log10", "raw")
CALIBRATIONS = ("none", "isotonic", "aggregate")


def _clean_params(params, whitelist):
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ModelError("params must be an object")
    kept, dropped = {}, []
    for k, v in params.items():
        if k in whitelist:
            kept[k] = v
        else:
            dropped.append(k)
    return kept, dropped


def _coerce(params):
    """JSON/Python-literal values -> safe python scalars/lists."""
    out = {}
    for k, v in params.items():
        if isinstance(v, (list, tuple)):
            out[k] = tuple(int(x) if isinstance(x, (int, float)) else x for x in v)
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        else:
            raise ModelError(f"parameter {k!r} has unsupported value {v!r}")
    return out


def make_regressor(name, params=None):
    if name not in REG_MODELS:
        raise ModelError(f"unknown reg model {name!r}; choose from {sorted(REG_MODELS)}")
    cls, family, whitelist = REG_MODELS[name]
    kept, dropped = _clean_params(params, whitelist)
    kw = _coerce(kept)
    if name == "hgb_quantile":
        q = float(kw.pop("quantile", 0.5))
        if not 0.05 <= q <= 0.95:
            raise ModelError("hgb_quantile.quantile must be in [0.05, 0.95]")
        kw.update(loss="quantile", quantile=q)
    elif name == "hgb_l2":
        kw.update(loss="squared_error")
    elif name == "hgb_absolute":
        kw.update(loss="absolute_error")
    elif name == "hgb_poisson":
        kw.update(loss="poisson")
    elif name in ("random_forest", "extra_trees", "gradient_boosting",
                  "decision_tree"):
        kw["random_state"] = RNG
        if name in ("random_forest", "extra_trees"):
            kw.setdefault("n_jobs", -1)
    elif name == "ridge":
        kw.setdefault("alpha", 1.0)
    elif name == "lasso":
        kw.setdefault("alpha", 1.0)
        kw.setdefault("max_iter", 20000)
    elif name == "elasticnet":
        kw.setdefault("alpha", 1.0)
        kw.setdefault("l1_ratio", 0.5)
        kw.setdefault("max_iter", 20000)
    elif name == "mlp":
        kw["random_state"] = RNG
        kw.setdefault("max_iter", 400)
    elif name == "knn":
        kw.setdefault("n_jobs", -1)
    elif name == "xgb":
        kw.setdefault("tree_method", "hist")
        kw.setdefault("random_state", RNG)
        kw.setdefault("verbosity", 0)
    if name == "hgb_poisson":
        pass
    return cls(**kw), family, dropped


def make_classifier(name, params=None):
    if name not in CLF_MODELS:
        raise ModelError(f"unknown clf model {name!r}; choose from {sorted(CLF_MODELS)}")
    cls, family, whitelist = CLF_MODELS[name]
    kept, dropped = _clean_params(params, whitelist)
    kw = _coerce(kept)
    if name in ("random_forest", "extra_trees", "gradient_boosting",
                "decision_tree"):
        kw["random_state"] = RNG
        if name in ("random_forest", "extra_trees"):
            kw.setdefault("n_jobs", -1)
    elif name == "logistic":
        kw.setdefault("max_iter", 4000)
        kw.setdefault("class_weight", "balanced")
        if kw.get("penalty") == "elasticnet":
            raise ModelError("logistic penalty='elasticnet' needs l1_ratio; use l1/l2/none")
    elif name == "mlp":
        kw["random_state"] = RNG
        kw.setdefault("max_iter", 400)
    elif name == "knn":
        kw.setdefault("n_jobs", -1)
    elif name == "xgb":
        kw.setdefault("tree_method", "hist")
        kw.setdefault("random_state", RNG)
        kw.setdefault("verbosity", 0)
        kw.setdefault("eval_metric", "logloss")
    return cls(**kw), family, dropped


def validate_model_spec(spec):
    reg = spec.get("reg")
    clf = spec.get("clf")
    if not isinstance(reg, dict) or not isinstance(clf, dict):
        raise ModelError("SPEC must contain 'reg' and 'clf' objects")
    if reg.get("model") not in REG_MODELS:
        raise ModelError(f"reg.model must be one of {sorted(REG_MODELS)}")
    if clf.get("model") not in CLF_MODELS:
        raise ModelError(f"clf.model must be one of {sorted(CLF_MODELS)}")
    target = reg.get("target", "log1p")
    if target not in TARGETS:
        raise ModelError(f"reg.target must be one of {list(TARGETS)}")
    if reg.get("model") == "hgb_poisson" and target != "raw":
        raise ModelError("reg.model 'hgb_poisson' requires reg.target 'raw'")
    calib = clf.get("calibrate", "none")
    if calib not in CALIBRATIONS:
        raise ModelError(f"clf.calibrate must be one of {list(CALIBRATIONS)}")
