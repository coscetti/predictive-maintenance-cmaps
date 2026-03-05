from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

import numpy as np
from sklearn.linear_model import ElasticNet, Ridge


@dataclass
class BaselineModelResult:
    name: str
    model: object


def train_ridge(X_train, y_train, alpha: float = 1.0) -> BaselineModelResult:
    m = Ridge(alpha=alpha, random_state=0)
    m.fit(X_train, y_train)
    return BaselineModelResult(name=f"ridge_alpha{alpha}", model=m)


def train_elasticnet(
    X_train,
    y_train,
    alpha: float = 0.01,
    l1_ratio: float = 0.2,
) -> BaselineModelResult:
    m = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=0, max_iter=50000)
    m.fit(X_train, y_train)
    return BaselineModelResult(name=f"elasticnet_a{alpha}_l1{l1_ratio}", model=m)