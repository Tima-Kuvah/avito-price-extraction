"""R3. Выбираем точный текст цены по оценкам R1 и признакам торга."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import VERTICALS, avito_scores
from ..ml import build_candidates, candidate_rows, load_train, price_answers, restore_scale
from ..prices import currency_pattern_v8
from .evaluate import read_oof


def features(dialogs, items, scores):
    """Строим признаки без target. Каждая строка — одно вхождение суммы."""
    if not scores.index.equals(items.index) or not scores.between(0, 1).all():
        raise ValueError("Ожидалась вероятность R1 для каждого кандидата по порядку")
    group = items["dialog"]
    accepted = scores.ge(0.5)
    restored = restore_scale(items.loc[accepted])
    amount = np.log10(1 + items["value"].astype(float))
    adjusted = np.log10(1 + restored["value"].astype(float)).reindex(items.index)
    maximum = adjusted.groupby(group).transform("max")
    position = items["message_index"]
    text = items["text"]
    # Уверенные ответы R1 часто очень близки к 0 или 1. Растягиваем края шкалы.
    p = scores.clip(1e-7, 1 - 1e-7)
    logit = np.log(p / (1 - p))
    frame = pd.DataFrame({
        "logit": logit,
        "gap": logit.groupby(group).transform("max") - logit,
        "amount": amount,
        "scale": items["scale"].ne(""),
        "currency": text.str.contains(r"руб|₽|€|\$|р\.?$", case=False),
        "round": items["value"].astype(float).mod(10).eq(0),
        "count": group.groupby(group).transform("size"),
        "accepted": accepted.groupby(group).transform("sum"),
        "repeats": text.groupby([group, text]).transform("size"),
        "after": position.groupby(group).transform("max") - position,
        "later_accepted": position.where(accepted).groupby(group).transform("max") - position,
        "same_message": text.groupby([group, position]).transform("size"),
        "last_in_message": text.groupby([group, position]).cumcount(ascending=False).eq(0),
        "b6_winner": adjusted.eq(maximum),
        "distance_to_max": maximum - adjusted.fillna(amount),
    })
    vertical = group.map(dialogs["vertical"])
    for name in sorted(VERTICALS):
        frame[name] = vertical.eq(name)
    return frame.astype(float)


def fit(frame, labels, booster="catboost", sample_weight=None):
    # Неглубокие деревья учат сочетания признаков, например разную роль суммы по категориям.
    if booster == "hist":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.07, max_leaf_nodes=9, min_samples_leaf=35,
            l2_regularization=2, early_stopping=False, random_state=42,
        ).fit(frame, labels.astype(int), sample_weight=sample_weight)
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=100, depth=6, learning_rate=0.07, l2_leaf_reg=2,
        random_seed=42, task_type="CPU", thread_count=4,
        verbose=False, allow_writing_files=False,
    ).fit(frame, labels.astype(int), sample_weight=sample_weight)


def answers(dialogs, items, scores, threshold):
    """Берём самую уверенную строку. Повторы одной цены не суммируем."""
    ranked = items.loc[scores.ge(threshold)].assign(probability=scores)
    ranked = ranked.sort_values("probability", ascending=False, kind="stable")
    best = ranked.drop_duplicates("dialog").set_index("dialog")["text"]
    return best.reindex(dialogs.index, fill_value="NONE")


def compare(dialogs, items, base, scores, thresholds, booster="catboost"):
    rows = {"R1+B6": price_answers(dialogs, items, base, recover_scale=True)}
    for threshold in thresholds:
        name = "CatBoost" if booster == "catboost" else "HistGB"
        rows[f"R3 {name} {threshold:.2f}"] = answers(dialogs, items, scores, threshold)
    table = pd.DataFrame({name: avito_scores(dialogs, a)["F1"] for name, a in rows.items()}).T
    table["Macro-F1"] = table.mean(axis=1)
    print(table.round(5).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, required=True, help="Папка с fold-0 … fold-4 обычной R1")
    parser.add_argument("--scores", type=Path, help="Оценки R1 на val или test из src.rubert.predict")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--booster", choices=["catboost", "hist"], default="catboost",
                        help="CatBoost или исходный HistGradientBoostingClassifier")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("Порог должен быть между 0 и 1")
    if args.split == "test" and (not args.output or not args.scores):
        parser.error("Для test нужны --scores и --output")
    if args.output and (not args.scores or args.output.exists()):
        parser.error("Для записи ответов нужны --scores и новое имя файла")

    train, folds = load_train(args.data_dir)
    items = build_candidates(train, folds, pattern=currency_pattern_v8)
    folders = [args.runs / f"fold-{k}" for k in range(5)]
    base = read_oof(train, items, folders, epoch=10)
    if not isinstance(base, pd.Series):
        parser.error("Ожидались оценки R1")
    frame = features(train, items, base)
    # Метка A равна единице при точном совпадении текста с target.
    if not args.scores:
        scores = pd.Series(index=items.index, dtype=float)
        for fold in range(5):
            held = items["fold"].eq(fold)
            model = fit(frame.loc[~held], items.loc[~held, "A"], args.booster)
            scores.loc[held] = model.predict_proba(frame.loc[held])[:, 1]
        print("Исследовательская проверка второго этапа на train")
        compare(train, items, base, scores, [0.25, 0.35, 0.4, 0.45, 0.5], args.booster)
        return

    model = fit(frame, items["A"], args.booster)
    dialogs = pd.read_csv(args.data_dir / f"{args.split}.csv", dtype="string", keep_default_na=False)
    candidates = candidate_rows(dialogs, pattern=currency_pattern_v8)
    raw = pd.read_csv(args.scores, index_col="candidate_id", dtype={"chat_id": "string"}, keep_default_na=False)
    if ("p_none" in raw or not raw.index.equals(candidates.index)
            or not raw["chat_id"].equals(candidates["dialog"].map(dialogs["chat_id"]))
            or not raw["message_index"].equals(candidates["message_index"])):
        raise ValueError("Файл оценок R1 не соответствует выборке")
    inputs = features(dialogs, candidates, raw["score"])
    scores = pd.Series(model.predict_proba(inputs)[:, 1], index=candidates.index)
    if args.split == "val":
        compare(dialogs, candidates, raw["score"], scores, [args.threshold], args.booster)
    if args.output:
        result = dialogs[["chat_id"]].copy()
        result["target_price"] = answers(dialogs, candidates, scores, args.threshold)
        result.to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
