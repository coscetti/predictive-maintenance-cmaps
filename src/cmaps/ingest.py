from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from cmaps.schema import CMapsSchema


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cmaps_txt(path: Path, schema: CMapsSchema) -> pd.DataFrame:
    """
    CMAPSS .txt è tipicamente whitespace-separated, senza header, con colonne:
    unit_id, cycle, setting_1..3, s_1..s_21 (+ eventuali spazi finali).
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    expected = 2 + schema.n_settings + schema.n_sensors
    if df.shape[1] != expected:
        raise ValueError(f"Unexpected column count in {path.name}: {df.shape[1]} vs {expected}")

    df.columns = schema.all_cols
    df["unit_id"] = df["unit_id"].astype("int32")
    df["cycle"] = df["cycle"].astype("int32")
    return df


def write_manifest(manifest_path: Path, items: Dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(items, indent=2))


def ingest_raw_to_parquet(
    raw_dir: Path,
    processed_dir: Path,
    manifests_dir: Path,
    train_file: str,
    test_file: str,
    rul_file: str,
    schema: CMapsSchema,
) -> Tuple[Path, Path, Path]:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    manifests_dir = Path(manifests_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_path = raw_dir / train_file
    test_path = raw_dir / test_file
    rul_path = raw_dir / rul_file

    train_df = read_cmaps_txt(train_path, schema)
    test_df = read_cmaps_txt(test_path, schema)

    # RUL file: una colonna, righe = numero unità in test, ordine = unit_id (tipicamente 1..N)
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, engine="python")
    if rul_df.shape[1] != 1:
        raise ValueError(f"Unexpected RUL file shape: {rul_df.shape}")
    rul_df.columns = ["rul_end"]
    rul_df["unit_id"] = (rul_df.index + 1).astype("int32")
    rul_df["rul_end"] = rul_df["rul_end"].astype("int32")
    rul_df = rul_df[["unit_id", "rul_end"]]

    out_train = processed_dir / "train_raw.parquet"
    out_test = processed_dir / "test_raw.parquet"
    out_rul = processed_dir / "rul_test.parquet"

    train_df.to_parquet(out_train, index=False)
    test_df.to_parquet(out_test, index=False)
    rul_df.to_parquet(out_rul, index=False)

    manifest = {
        "files": {
            "train": {"name": train_file, "sha256": _sha256_file(train_path)},
            "test": {"name": test_file, "sha256": _sha256_file(test_path)},
            "rul": {"name": rul_file, "sha256": _sha256_file(rul_path)},
        },
        "rows": {
            "train": int(len(train_df)),
            "test": int(len(test_df)),
            "rul": int(len(rul_df)),
        },
        "units": {
            "train": int(train_df["unit_id"].nunique()),
            "test": int(test_df["unit_id"].nunique()),
        },
        "schema": {"n_settings": schema.n_settings, "n_sensors": schema.n_sensors},
    }
    write_manifest(manifests_dir / "ingest_manifest.json", manifest)

    return out_train, out_test, out_rul