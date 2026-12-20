"""R3.2 или R3.4 с порогами R3.2 и усреднением вероятностей после бустинга.

Запуск из корня проекта с готовыми оценками пяти моделей R1:
python -m src.rubert.r32_ensemble --data-dir data --runs runs/r1-20261220-174148 --version R3.4 --output answer.csv

Для каждого фолда k нужен отдельный файл r3-test-fold{k}.csv из src.rubert.predict
с флагом --scores и одной моделью fold-k/best. Для --validate нужны и файлы r3-val-fold{k}.csv.
"""

import argparse
from pathlib import Path

import pandas as pd

from ..metrics import avito_scores
from ..ml import build_candidates, candidate_rows, load_train
from ..prices import currency_pattern_v8
from .evaluate import read_oof
from .pairwise import rerank, train_pair_model
from .r3 import answers, features, fit
from .r3_experiments import interaction_features
from .r4 import language_features


# Пороги выбраны по OOF R3.2 на train, до сравнения вариантов ансамбля на val.
THRESHOLDS = {"Goods": 0.42, "Realty": 0.48, "Services": 0.36, "Transport": 0.34}


def booster_inputs(dialogs, items, base, context, version):
    frame = features(dialogs, items, base).join(context)
    if version == "R3.4":
        local, _ = language_features(dialogs, items, base)
        frame = frame.join(local)
    return frame


def train_booster(data_dir, runs, version="R3.2", with_pairs=False):
    dialogs, folds = load_train(data_dir)
    items = build_candidates(dialogs, folds, pattern=currency_pattern_v8)
    folders = [runs / f"fold-{k}" for k in range(5)]
    base = read_oof(dialogs, items, folders, epoch=10)
    if not isinstance(base, pd.Series):
        raise ValueError("Для ансамбля нужны оценки R1")
    frame = booster_inputs(dialogs, items, base, interaction_features(dialogs, items), version)
    model = fit(frame, items["A"], "hist")
    if with_pairs:
        return model, train_pair_model(dialogs, items, frame)
    return model


def read_fold(path, dialogs, items):
    raw = pd.read_csv(path, index_col="candidate_id", dtype={"chat_id": "string"}, keep_default_na=False)
    if ("p_none" in raw or not raw.index.equals(items.index)
            or not raw["chat_id"].equals(items["dialog"].map(dialogs["chat_id"]))
            or not raw["message_index"].equals(items["message_index"])):
        raise ValueError(f"Файл {path} не соответствует кандидатам R1")
    return raw["score"].astype(float)


def predict(model, dialogs, scores_dir, split, version="R3.2", pair_model=None):
    items = candidate_rows(dialogs, pattern=currency_pattern_v8)
    folds = (read_fold(scores_dir / f"r3-{split}-fold{k}.csv", dialogs, items) for k in range(5))
    return predict_scores(model, dialogs, items, folds, version, pair_model)


def predict_scores(model, dialogs, items, folds, version, pair_model=None):
    if items.empty:
        return pd.Series("NONE", index=dialogs.index)
    context = interaction_features(dialogs, items)
    probabilities = []
    pair_inputs = []
    for base in folds:
        # У каждой R1 свои прошедшие порог кандидаты, поэтому и B6 вычисляем отдельно.
        inputs = booster_inputs(dialogs, items, base, context, version)
        probabilities.append(model.predict_proba(inputs)[:, 1])
        if pair_model is not None:
            pair_inputs.append(inputs)
    if len(probabilities) != 5:
        raise ValueError("Ожидались оценки пяти фолдов R1")
    scores = pd.Series(sum(probabilities) / len(probabilities), index=items.index)
    limits = items["dialog"].map(dialogs["vertical"]).map(THRESHOLDS)
    if limits.isna().any() or not scores.between(0, 1).all():
        raise ValueError("Проверьте категории и оценки бустинга")
    result = answers(dialogs, items, scores, limits)
    if pair_model is not None:
        result = rerank(pair_model, items, scores, sum(pair_inputs) / len(pair_inputs), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, required=True, help="Папка с пятью фолдами R1")
    parser.add_argument("--scores-dir", type=Path, default=Path("runs"))
    parser.add_argument("--version", choices=["R3.2", "R3.4"], default="R3.2")
    parser.add_argument("--words", action="store_true", help="Проверять словесные цены при NONE. Нужны веса R1")
    parser.add_argument("--rerank", action="store_true", help="Сравнить два лучших фрагмента R3.4")
    parser.add_argument("--validate", action="store_true", help="Вывести качество на val")
    parser.add_argument("--output", type=Path, help="Новый CSV для test")
    args = parser.parse_args()
    if not args.validate and not args.output:
        parser.error("Нужен --validate или --output")
    if args.output and args.output.exists():
        parser.error("Выберите новое имя, чтобы сохранить предыдущий результат")
    if args.rerank and args.version != "R3.4":
        parser.error("--rerank требует --version R3.4")
    model = train_booster(args.data_dir, args.runs, args.version, args.rerank)
    pair_model = None
    if args.rerank:
        model, pair_model = model
    for split, enabled in (("val", args.validate), ("test", args.output)):
        if not enabled:
            continue
        dialogs = pd.read_csv(args.data_dir / f"{split}.csv", dtype="string", keep_default_na=False)
        if dialogs["chat_id"].duplicated().any() or dialogs["chat_id"].str.strip().eq("").any():
            raise ValueError("Нужны уникальные непустые chat_id")
        prediction = predict(model, dialogs, args.scores_dir, split, args.version, pair_model)
        if args.words:
            from .word_prices import recover_words

            prediction = recover_words(dialogs, prediction, args.runs)
        if split == "val":
            f1 = avito_scores(dialogs, prediction)["F1"]
            print(f1.round(5).to_string(), f"\nMacro-F1 {f1.mean():.7f}")
        else:
            dialogs[["chat_id"]].assign(target_price=prediction).to_csv(args.output, index=False, mode="x")
            print(f"Записано {len(prediction)} строк в {args.output}")


if __name__ == "__main__":
    main()
