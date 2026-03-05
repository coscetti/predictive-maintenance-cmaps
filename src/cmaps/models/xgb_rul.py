from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import xgboost as xgb


@dataclass
class XGBTrainArtifacts:
    booster: xgb.Booster
    best_iteration: int
    best_score: float


def train_xgb_regressor_native(
    X_train,
    y_train,
    X_val,
    y_val,
    params: Dict[str, Any],
    early_stopping_rounds: int = 50,
    seed: int = 42,
    num_boost_round: int = 5000,
) -> XGBTrainArtifacts:
    """
    Usa xgb.train() (API nativa) per avere early stopping garantito, indipendente
    da variazioni dell'API sklearn wrapper.
    """
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    # Params: traduciamo/normalizziamo il set minimo necessario
    p = dict(params)
    # L'API nativa vuole "objective" + metriche in evals
    p.setdefault("objective", "reg:squarederror")
    p.setdefault("seed", seed)

    # Evita warning di parametri non compatibili: se arrivano da config sklearn-style
    # (es. n_estimators) non servono qui.
    p.pop("n_estimators", None)

    evals = [(dtrain, "train"), (dval, "val")]

    booster = xgb.train(
        params=p,
        dtrain=dtrain,
        num_boost_round=num_boost_round,
        evals=evals,
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=False,
    )

    best_iter = int(booster.best_iteration) if booster.best_iteration is not None else 0
    best_score = float(booster.best_score) if booster.best_score is not None else float("nan")
    return XGBTrainArtifacts(booster=booster, best_iteration=best_iter, best_score=best_score)