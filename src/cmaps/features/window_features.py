from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowFeatureConfig:
    window: int
    min_periods: int


def _add_group_rolling_features(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    value_cols: List[str],
    cfg: WindowFeatureConfig,
) -> pd.DataFrame:
    """
    Rolling features per unità:
    - delta (x_t - x_{t-1})
    - rolling mean/std/min/max
    - EWMA (span=window) come proxy di trend
    Nota: slope “vera” è più costosa; la aggiungiamo eventualmente dopo.
    """
    df = df.sort_values([group_col, time_col]).reset_index(drop=True)

    g = df.groupby(group_col, sort=False)

    # delta
    for c in value_cols:
        df[f"{c}__delta1"] = g[c].diff().astype("float32")

    # rolling aggregations
    rolled = g[value_cols].rolling(window=cfg.window, min_periods=cfg.min_periods)

    mean_df = rolled.mean().reset_index(level=0, drop=True).astype("float32")
    std_df = rolled.std(ddof=0).reset_index(level=0, drop=True).astype("float32")
    min_df = rolled.min().reset_index(level=0, drop=True).astype("float32")
    max_df = rolled.max().reset_index(level=0, drop=True).astype("float32")

    mean_df.columns = [f"{c}__roll{cfg.window}_mean" for c in value_cols]
    std_df.columns = [f"{c}__roll{cfg.window}_std" for c in value_cols]
    min_df.columns = [f"{c}__roll{cfg.window}_min" for c in value_cols]
    max_df.columns = [f"{c}__roll{cfg.window}_max" for c in value_cols]

    df = pd.concat([df, mean_df, std_df, min_df, max_df], axis=1)

    # EWMA (per unità)
    for c in value_cols:
        df[f"{c}__ewm{cfg.window}"] = g[c].transform(
            lambda s: s.ewm(span=cfg.window, adjust=False).mean()
        ).astype("float32")

    return df


def build_window_feature_matrix(
    df: pd.DataFrame,
    feature_cols: List[str],
    cfg: WindowFeatureConfig,
    target_col: Optional[str] = "rul",
) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Input: df con colonne base (unit_id, cycle, settings/sensors, target opzionale)
    Output:
      X: solo colonne feature (rolling+delta+ewm)
      y: target se presente
    """
    enriched = _add_group_rolling_features(
        df=df,
        group_col="unit_id",
        time_col="cycle",
        value_cols=feature_cols,
        cfg=cfg,
    )

    # Drop delle righe iniziali per cui rolling non è stabile (min_periods)
    # Strategia: richiedi che TUTTE le feature principali non siano NaN.
    roll_mean_cols = [f"{c}__roll{cfg.window}_mean" for c in feature_cols]
    keep_mask = ~enriched[roll_mean_cols].isna().any(axis=1)

    enriched = enriched.loc[keep_mask].reset_index(drop=True)

    # X = tutte le colonne generate (esclude id, cycle, target)
    exclude = {"unit_id", "cycle"}
    if target_col and target_col in enriched.columns:
        exclude.add(target_col)

    X = enriched.drop(columns=[c for c in exclude if c in enriched.columns])

    y = None
    if target_col and target_col in enriched.columns:
        y = enriched[target_col].astype("float32")

    return X, y