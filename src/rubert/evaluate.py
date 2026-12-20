"""Общая оценка R1 или R2 по сохранённым предсказаниям пяти фолдов."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ..ml import build_candidates, load_train
from ..prices import currency_pattern_v8


def read_oof(dialogs, items, runs, epoch=None):
    scores = pd.Series(index=items.index, dtype=float)
    none = pd.Series(index=items.index, dtype=float)
    is_ranking = None
    services_head = None
    seen = set()
    for folder in runs:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        fold = config["fold"]
        if services_head is None:
            services_head = config.get("services_head", False)
        elif services_head != config.get("services_head", False):
            raise ValueError("Нельзя смешивать фолды с разным числом голов")
        if is_ranking is None:
            is_ranking = config.get("ranking", False)
        elif is_ranking != config.get("ranking", False):
            raise ValueError("Нельзя смешивать фолды R1 и R2")
        if fold not in range(5) or fold in seen or config["smoke"]:
            raise ValueError(f"{folder} не является отдельным обученным фолдом")
        seen.add(fold)
        selected = epoch
        if selected is None:
            selected = json.loads((folder / "best_epoch.json").read_text(encoding="utf-8"))["epoch"]
        frame = pd.read_csv(
            folder / f"scores_{selected}.csv", index_col="candidate_id",
            dtype={"chat_id": "string"}, keep_default_na=False,
        )
        expected = items.loc[items["fold"].eq(fold)]
        if not frame.index.equals(expected.index):
            raise ValueError(f"Фолд {fold} содержит другой набор кандидатов")
        ids = expected["dialog"].map(dialogs["chat_id"]).astype("string")
        if not frame["chat_id"].equals(ids) or not frame["message_index"].equals(expected["message_index"]):
            raise ValueError(f"Фолд {fold} не соответствует текущим данным")
        scores.loc[expected.index] = frame["score"].astype(float)
        if is_ranking:
            none.loc[expected.index] = frame["p_none"].astype(float)

    if seen != set(range(5)) or not scores.between(0, 1).all():
        raise ValueError("Нужны оценки от 0 до 1 для всех кандидатов пяти фолдов")
    if is_ranking:
        if not none.between(0, 1).all():
            raise ValueError("Некорректная вероятность NONE")
        return pd.DataFrame({"score": scores, "p_none": none})
    return scores


def main():
    from . import ranking
    from .train import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, nargs=5, required=True)
    parser.add_argument("--epoch", type=int, help="Одна эпоха для всех фолдов вместо лучших")
    args = parser.parse_args()
    dialogs, folds = load_train(args.data_dir)
    items = build_candidates(dialogs, folds, pattern=currency_pattern_v8)
    scores = read_oof(dialogs, items, args.runs, args.epoch)
    metric = ranking.evaluate if isinstance(scores, pd.DataFrame) else evaluate
    print(pd.DataFrame(metric(dialogs, items, scores)).round(6).to_string())


if __name__ == "__main__":
    main()
