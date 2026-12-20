"""Получение answer.csv из корня проекта через python -m src.predict."""

import argparse
from pathlib import Path

import pandas as pd

from .prices import predict_v6, predict_v7, predict_v8

PREDICTORS = {"v6": predict_v6, "v7": predict_v7, "v8": predict_v8}
DEFAULT_VERSION = "r3.4"


def main():
    parser = argparse.ArgumentParser(description=f"Получить answer.csv. По умолчанию используется {DEFAULT_VERSION.upper()}.")
    parser.add_argument("test_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--validate", action="store_true", help="Показать метрики R3.4 на val")
    parser.add_argument("--release", type=Path, help="Папка с manifest.json и scores.npz для R3.4")
    parser.add_argument(
        "--version", choices=["r3.4", "b4.3-v8", "b6", "b8", "b8.1", *PREDICTORS], default=DEFAULT_VERSION
    )
    args = parser.parse_args()
    if args.version != "r3.4" and (args.validate or args.release):
        parser.error("--validate и --release доступны для R3.4")
    data_dir = args.test_csv.parent
    inputs = [args.test_csv, data_dir / "train.csv", data_dir / "val.csv"]
    if any(path.resolve() == args.output.resolve() for path in inputs):
        parser.error("Входной и выходной файлы должны различаться")
    test = pd.read_csv(args.test_csv, encoding="utf-8", dtype="string", keep_default_na=False)
    if not test["chat_id"].is_unique or test["chat_id"].str.strip().eq("").any():
        raise ValueError("Нужны уникальные непустые chat_id")
    answer = test[["chat_id"]].copy()
    if args.version == "r3.4":
        from .rubert.release import RELEASE, reproduce

        answer["target_price"] = reproduce(args.test_csv, test, args.release or RELEASE, validate=args.validate)
    elif args.version not in PREDICTORS:
        from .ml import load_clean_train, predict_b43_v8

        answer["target_price"] = predict_b43_v8(
            load_clean_train(data_dir), test,
            use_local=args.version in ("b8", "b8.1"),
            recover_scale=args.version in ("b6", "b8.1"),
        )
    else:
        answer["target_price"] = test["payload"].map(PREDICTORS[args.version])
    answer.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Записано {len(answer)} строк в {args.output}")


if __name__ == "__main__":
    main()
