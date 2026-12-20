"""Запуск базового решения из корня проекта через python -m src.predict."""

import argparse
from pathlib import Path

import pandas as pd

from .prices import predict_v6, predict_v7


def main():
    parser = argparse.ArgumentParser(description="Сформировать answer.csv с помощью регулярных выражений")
    parser.add_argument("test_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--version", choices=("v6", "v7"), default="v7")
    args = parser.parse_args()
    if args.test_csv.resolve() == args.output.resolve():
        parser.error("Входной и выходной файлы должны различаться")
    test = pd.read_csv(args.test_csv, encoding="utf-8", dtype="string", keep_default_na=False)
    if not test["chat_id"].is_unique or test["chat_id"].str.strip().eq("").any():
        raise ValueError("Нужны уникальные непустые chat_id")
    answer = test[["chat_id"]].copy()
    predict = predict_v7 if args.version == "v7" else predict_v6
    answer["target_price"] = test["payload"].map(predict)
    answer.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Записано {len(answer)} строк в {args.output}")


if __name__ == "__main__":
    main()
