from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict

import numpy as np
import pandas as pd


@dataclass
class ColumnStandardScaler:
    """
    Scaler per-colonna (tipo StandardScaler) ma serializzabile facilmente e controllabile.
    Fit su train-only per evitare leakage.
    """
    means_: Dict[str, float] | None = None
    stds_: Dict[str, float] | None = None

    def fit(self, df: pd.DataFrame, cols: List[str]) -> "ColumnStandardScaler":
        means = {}
        stds = {}
        for c in cols:
            v = df[c].astype("float32")
            m = float(v.mean())
            s = float(v.std(ddof=0))
            if s == 0.0:
                s = 1.0  # evita divisione per zero su colonne costanti
            means[c] = m
            stds[c] = s
        self.means_ = means
        self.stds_ = stds
        return self

    def transform(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        if self.means_ is None or self.stds_ is None:
            raise ValueError("Scaler not fitted")
        out = df.copy()
        for c in cols:
            out[c] = (out[c].astype("float32") - self.means_[c]) / self.stds_[c]
        return out

    def fit_transform(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        return self.fit(df, cols).transform(df, cols)