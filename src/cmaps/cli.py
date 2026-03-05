from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml

from cmaps.etl import run_etl
from cmaps.ingest import ingest_raw_to_parquet
from cmaps.schema import CMapsSchema


def load_yaml(path: str | Path) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def cmd_ingest(config_path: str) -> None:
    cfg = load_yaml(config_path)["dataset"]
    schema = CMapsSchema(n_settings=cfg["n_settings"], n_sensors=cfg["n_sensors"])
    ingest_raw_to_parquet(
        raw_dir=Path(cfg["raw_dir"]),
        processed_dir=Path(cfg["processed_dir"]),
        manifests_dir=Path(cfg["manifests_dir"]),
        train_file=cfg["train_file"],
        test_file=cfg["test_file"],
        rul_file=cfg["rul_file"],
        schema=schema,
    )


def cmd_etl(config_path: str) -> None:
    cfg = load_yaml(config_path)["dataset"]
    run_etl(processed_dir=Path(cfg["processed_dir"]), rul_cap=cfg.get("rul_cap"))


def cmd_run(experiment_path: str) -> None:
    exp = load_yaml(experiment_path)
    dataset_cfg_path = exp["dataset_ref"]["dataset_config"]
    dataset_cfg = load_yaml(dataset_cfg_path)

    from cmaps.run import run_experiment

    run_dir = run_experiment(experiment_cfg=exp, dataset_cfg=dataset_cfg)
    print(str(run_dir))   


def main() -> None:
    p = argparse.ArgumentParser(prog="cmaps")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--config", required=True)

    p_etl = sub.add_parser("etl")
    p_etl.add_argument("--config", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--config", required=True)

    args = p.parse_args()

    if args.cmd == "ingest":
        cmd_ingest(args.config)
    elif args.cmd == "etl":
        cmd_etl(args.config)
    elif args.cmd == "run":
        cmd_run(args.config)
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    main()