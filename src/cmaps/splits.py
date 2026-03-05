from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class UnitSplit:
    train_units: np.ndarray
    val_units: np.ndarray


def split_units_grouped(
    df: pd.DataFrame,
    val_frac_units: float,
    seed: int,
) -> UnitSplit:
    """
    Split per unità: nessuna unità compare sia in train che in validation.
    Questo è lo scenario principale: generalizzazione a motori nuovi (unseen engines).
    """
    units = np.array(sorted(df["unit_id"].unique()))
    if not (0.0 < val_frac_units < 1.0):
        raise ValueError("val_frac_units must be in (0, 1)")

    rng = np.random.default_rng(seed)
    rng.shuffle(units)

    n_val = max(1, int(round(len(units) * val_frac_units)))
    val_units = np.sort(units[:n_val])
    train_units = np.sort(units[n_val:])

    if len(train_units) == 0:
        raise ValueError("Split produced empty train_units. Reduce val_frac_units.")

    return UnitSplit(train_units=train_units, val_units=val_units)


def assert_no_unit_leakage(train_units: Iterable[int], val_units: Iterable[int]) -> None:
    train_set = set(map(int, train_units))
    val_set = set(map(int, val_units))
    inter = train_set.intersection(val_set)
    if inter:
        raise AssertionError(f"Unit leakage detected. Overlap: {sorted(list(inter))[:10]}")