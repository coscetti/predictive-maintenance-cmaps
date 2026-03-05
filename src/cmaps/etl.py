from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ETLOutputs:
    train: Path
    test: Path
    test_last_cycle: Path


def _cap_rul(rul: pd.Series, cap: Optional[int]) -> pd.Series:
    if cap is None:
        return rul
    return np.minimum(rul, cap).astype("int32")


def build_train_with_rul(train_raw: pd.DataFrame, rul_cap: Optional[int]) -> pd.DataFrame:
    """
    Per ogni unità: RUL = max_cycle(unit) - cycle.
    """
    max_cycle = train_raw.groupby("unit_id")["cycle"].max().rename("max_cycle")
    df = train_raw.merge(max_cycle, on="unit_id", how="left")
    df["rul"] = (df["max_cycle"] - df["cycle"]).astype("int32")
    df["rul"] = _cap_rul(df["rul"], rul_cap)
    df = df.drop(columns=["max_cycle"])
    return df


def build_test_last_cycle(test_raw: pd.DataFrame, rul_test: pd.DataFrame, rul_cap: Optional[int]) -> pd.DataFrame:
    """
    Il file RUL_FD00x dà il RUL “oltre l’ultimo ciclo osservato” per ciascuna unità test.
    Quindi il RUL vero all'ultimo ciclo osservato è rul_end.
    """
    last = test_raw.groupby("unit_id")["cycle"].max().rename("last_cycle").reset_index()
    last = last.merge(rul_test, on="unit_id", how="left")
    if last["rul_end"].isna().any():
        raise ValueError("Missing rul_end after merge; check unit_id alignment")
    last["rul"] = _cap_rul(last["rul_end"].astype("int32"), rul_cap)
    last = last.drop(columns=["rul_end"])
    return last


def run_etl(
    processed_dir: Path,
    rul_cap: Optional[int],
) -> ETLOutputs:
    processed_dir = Path(processed_dir)

    train_raw = pd.read_parquet(processed_dir / "train_raw.parquet")
    test_raw = pd.read_parquet(processed_dir / "test_raw.parquet")
    rul_test = pd.read_parquet(processed_dir / "rul_test.parquet")

    train = build_train_with_rul(train_raw, rul_cap=rul_cap)
    test = test_raw.copy()

    # Per report/scoring per unità test: target disponibile solo all’ultimo ciclo
    test_last = build_test_last_cycle(test_raw, rul_test, rul_cap=rul_cap)

    out_train = processed_dir / "train_etl.parquet"
    out_test = processed_dir / "test_etl.parquet"
    out_test_last = processed_dir / "test_last_cycle.parquet"

    train.to_parquet(out_train, index=False)
    test.to_parquet(out_test, index=False)
    test_last.to_parquet(out_test_last, index=False)

    return ETLOutputs(train=out_train, test=out_test, test_last_cycle=out_test_last)