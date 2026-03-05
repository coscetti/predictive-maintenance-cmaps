from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import xgboost as xgb

from cmaps.schema import CMapsSchema
from cmaps.splits import split_units_grouped, assert_no_unit_leakage
from cmaps.features.scaling import ColumnStandardScaler
from cmaps.features.window_features import WindowFeatureConfig, build_window_feature_matrix
from cmaps.models.baselines import train_ridge, train_elasticnet
from cmaps.models.xgb_rul import train_xgb_regressor_native
from cmaps.evaluation.metrics import mae, rmse


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    figures_dir: Path
    tables_dir: Path
    models_dir: Path


def _make_run_dirs(base_out_dir: Path, run_name: str) -> RunPaths:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_out_dir / f"{ts}__{run_name}"
    figures_dir = run_dir / "reports" / "figures"
    tables_dir = run_dir / "reports" / "tables"
    models_dir = run_dir / "models"
    for p in [figures_dir, tables_dir, models_dir]:
        p.mkdir(parents=True, exist_ok=True)
    return RunPaths(run_dir=run_dir, figures_dir=figures_dir, tables_dir=tables_dir, models_dir=models_dir)


def run_experiment(
    experiment_cfg: Dict[str, Any],
    dataset_cfg: Dict[str, Any],
) -> Path:
    seed = int(experiment_cfg["run"]["seed"])
    run_name = str(experiment_cfg["run"]["name"])
    base_out = Path(experiment_cfg["run"]["out_dir"])

    paths = _make_run_dirs(base_out, run_name)

    # Load dataset
    processed_dir = Path(dataset_cfg["dataset"]["processed_dir"])
    train_df = pd.read_parquet(processed_dir / "train_etl.parquet")

    # Schema: define raw feature columns (settings + sensors)
    schema = CMapsSchema(
        n_settings=int(dataset_cfg["dataset"]["n_settings"]),
        n_sensors=int(dataset_cfg["dataset"]["n_sensors"]),
    )
    raw_feature_cols = schema.setting_cols + schema.sensor_cols

    # Split by unit (unseen engines validation)
    split_cfg = experiment_cfg["split"]
    unit_split = split_units_grouped(
        train_df,
        val_frac_units=float(split_cfg["val_frac_units"]),
        seed=seed,
    )
    assert_no_unit_leakage(unit_split.train_units, unit_split.val_units)

    train_units = set(map(int, unit_split.train_units))
    val_units = set(map(int, unit_split.val_units))

    df_train_units = train_df[train_df["unit_id"].isin(train_units)].copy()
    df_val_units = train_df[train_df["unit_id"].isin(val_units)].copy()

    # Scaling: fit ONLY on train units to prevent leakage
    scaler = ColumnStandardScaler().fit(df_train_units, cols=raw_feature_cols)
    df_train_units_scaled = scaler.transform(df_train_units, cols=raw_feature_cols)
    df_val_units_scaled = scaler.transform(df_val_units, cols=raw_feature_cols)

    # Window features
    feat_cfg = experiment_cfg["features"]
    wcfg = WindowFeatureConfig(
        window=int(feat_cfg["window"]),
        min_periods=int(feat_cfg["min_periods"]),
    )

    X_train, y_train = build_window_feature_matrix(
        df_train_units_scaled,
        feature_cols=raw_feature_cols,
        cfg=wcfg,
        target_col="rul",
    )
    X_val, y_val = build_window_feature_matrix(
        df_val_units_scaled,
        feature_cols=raw_feature_cols,
        cfg=wcfg,
        target_col="rul",
    )

    # Ensure same columns
    X_val = X_val.reindex(columns=X_train.columns, fill_value=0.0)

    # Metrics scaffold
    metrics = {
        "run_name": run_name,
        "seed": seed,
        "split": {
            "n_units_total": int(train_df["unit_id"].nunique()),
            "n_units_train": int(len(train_units)),
            "n_units_val": int(len(val_units)),
        },
        "features": {
            "window": wcfg.window,
            "min_periods": wcfg.min_periods,
            "n_features": int(X_train.shape[1]),
            "n_rows_train": int(X_train.shape[0]),
            "n_rows_val": int(X_val.shape[0]),
        },
        "models": {},
    }

    # Baselines
    baseline_results = []
    baseline_results.append(train_ridge(X_train, y_train, alpha=1.0))
    baseline_results.append(train_elasticnet(X_train, y_train, alpha=0.01, l1_ratio=0.2))

    for res in baseline_results:
        pred = res.model.predict(X_val)
        metrics["models"][res.name] = {
            "mae": mae(y_val, pred),
            "rmse": rmse(y_val, pred),
        }

    # Main model: XGBoost (native API with early stopping)
    model_cfg = experiment_cfg["model"]
    if model_cfg["type"] != "xgb":
        raise ValueError("Only model.type == 'xgb' supported in this step")

    params = dict(model_cfg["params"])
    num_boost_round = int(params.get("n_estimators", 5000))

    xgb_art = train_xgb_regressor_native(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        params=params,
        early_stopping_rounds=int(model_cfg.get("early_stopping_rounds", 50)),
        seed=seed,
        num_boost_round=num_boost_round,
    )

    dval = xgb.DMatrix(X_val)
    xgb_pred = xgb_art.booster.predict(dval, iteration_range=(0, xgb_art.best_iteration + 1))

    metrics["models"]["xgb"] = {
        "mae": mae(y_val, xgb_pred),
        "rmse": rmse(y_val, xgb_pred),
        "best_iteration": int(xgb_art.best_iteration),
        "best_score": float(xgb_art.best_score),
    }

    # Persist artifacts
    (paths.run_dir / "config").mkdir(parents=True, exist_ok=True)
    (paths.run_dir / "config" / "experiment.json").write_text(json.dumps(experiment_cfg, indent=2))
    (paths.run_dir / "config" / "dataset.json").write_text(json.dumps(dataset_cfg, indent=2))
    (paths.run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Save validation predictions (for later plots/reporting)
    pred_df = pd.DataFrame(
        {
            "y_true": np.asarray(y_val, dtype=float),
            "y_pred": np.asarray(xgb_pred, dtype=float),
        }
    )
    pred_df.to_parquet(paths.tables_dir / "val_predictions_xgb.parquet", index=False)

    # Save model
    xgb_art.booster.save_model(str(paths.models_dir / "xgb_model.json"))

    return paths.run_dir