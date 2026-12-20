"""R3.1–R3.3. Сравнение на сохранённых оценках R1 без запуска трансформера."""

import argparse
import json
import math
import re
from itertools import groupby
from pathlib import Path

import pandas as pd

from ..metrics import avito_scores
from ..ml import build_candidates, candidate_rows, load_train, price_answers
from ..prices import currency_pattern_v8, extract_candidates
from .evaluate import read_oof
from .r3 import answers, features, fit


OFFER = re.compile(
    r"бюджет|готов|рассчитыва|рассчит[аы]|предлаг|максимум|потолок|уложи|устроит|"
    r"заплачу|\bдам\b|соглас|рассмотр|сможете за|сделаете за", re.I
)


def interaction_features(dialogs, items):
    """История чисел до текущей реплики. Сравниваем суммы с явными множителями."""
    rows = {}
    ordered = items.sort_values(["dialog", "message_index"], kind="stable")
    for dialog, group in groupby(ordered.itertuples(), key=lambda row: row.dialog):
        payload = dialogs.at[dialog, "payload"]
        messages = json.loads(payload)
        seller = iter(extract_candidates(payload, currency_pattern_v8, seller=True))
        current = next(seller, None)
        first_seller, last_seller, first_buyer = {}, {}, {}
        last_number = None
        for index, batch in groupby(group, key=lambda row: row.message_index):
            candidates = list(batch)
            while current is not None and current.message_index < index:
                first_seller.setdefault(current.value, current.message_index)
                last_seller[current.value] = current.message_index
                last_number = current.value
                current = next(seller, None)
            text = messages[index]["text"]
            for row in candidates:
                value = row.value
                mentioned = value in last_seller
                rows[row.Index] = {
                    "seller_mentioned": mentioned,
                    "buyer_mentioned": value in first_buyer,
                    "seller_first": mentioned and first_seller[value] < first_buyer.get(value, index),
                    "seller_distance": index - last_seller[value] if mentioned else None,
                    "log_ratio": (math.log10(1 + value) - math.log10(1 + last_number)
                                  if last_number is not None else None),
                    "offer_words": bool(OFFER.search(text)),
                    "question": "?" in text,
                }
            for row in candidates:
                first_buyer.setdefault(row.value, index)
    return pd.DataFrame.from_dict(rows, orient="index").reindex(items.index).astype(float)


def fit_variant(frame, labels, mode):
    services = frame["Services"].eq(1)
    if mode == "separate":
        return fit(frame.loc[services], labels.loc[services], "hist")
    if mode == "weighted":
        return fit(frame, labels, "hist", sample_weight=1 + 2 * services.astype(float))
    return fit(frame, labels, "hist")


def oof_scores(items, frame, mode="shared"):
    scores = pd.Series(index=items.index, dtype=float)
    for fold in range(5):
        held = items["fold"].eq(fold)
        model = fit_variant(frame.loc[~held], items.loc[~held, "A"], mode)
        if mode != "shared":
            held = held & frame["Services"].eq(1)
        scores.loc[held] = model.predict_proba(frame.loc[held])[:, 1]
    return scores


def choose_rules(train, items, scores, b6):
    """Оптимизируем F1 каждой категории по OOF. При равенстве предпочитаем порог ближе к 0,35."""
    grid = sorted(range(5, 96), key=lambda k: abs(k - 35))
    # Победитель внутри диалога одинаков при всех порогах, меняется только решение NONE.
    top = answers(train, items, scores, 0)
    confidence = scores.groupby(items["dialog"]).max().reindex(train.index, fill_value=0)
    quality = {}
    for k in grid:
        prediction = top.where(confidence.ge(k / 100), "NONE")
        quality[k / 100] = avito_scores(train, prediction)["F1"]
    table = pd.DataFrame(quality)
    thresholds = table.idxmax(axis=1).to_dict()
    use_b6 = avito_scores(train, b6)["F1"] > table.max(axis=1)
    return thresholds, use_b6[use_b6].index.tolist()


def variants(dialogs, items, b6, original, extended, thresholds, use_b6):
    limits = items["dialog"].map(dialogs["vertical"]).map(thresholds)
    if limits.isna().any():
        raise ValueError("Для части кандидатов не задан порог категории")
    tuned = answers(dialogs, items, extended, limits)
    return {
        "R1+B6": b6,
        "R3": answers(dialogs, items, original, 0.35),
        "R3.1": answers(dialogs, items, extended, 0.35),
        "R3.2": tuned,
        "R3.3": tuned.mask(dialogs["vertical"].isin(use_b6), b6),
    }


def report(dialogs, predictions):
    table = pd.DataFrame({name: avito_scores(dialogs, a)["F1"] for name, a in predictions.items()}).T
    table["Macro-F1"] = table.mean(axis=1)
    print(table.round(5).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--version", choices=["R3", "R3.1", "R3.2", "R3.3", "separate", "weighted"])
    parser.add_argument("--services", action="store_true", help="Сравнить отдельную и взвешенную модели Services")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.split == "test" or args.output) and not (args.output and args.version):
        parser.error("Для сохранения укажите --output и --version")
    if args.output and args.output.exists():
        parser.error("Укажите новое имя файла")

    train, folds = load_train(args.data_dir)
    items = build_candidates(train, folds, pattern=currency_pattern_v8)
    base = read_oof(train, items, [args.runs / f"fold-{k}" for k in range(5)], epoch=10)
    frame = features(train, items, base)
    extended = frame.join(interaction_features(train, items))
    b6 = price_answers(train, items, base, recover_scale=True)
    scores = oof_scores(items, extended)
    thresholds, use_b6 = choose_rules(train, items, scores, b6)
    print("Пороги по OOF", thresholds, "Категории B6", use_b6, flush=True)
    modes = [name for name in ("separate", "weighted") if args.services or args.version == name]
    service_thresholds = {}
    if args.split == "val":
        print("Train, OOF второго этапа")
        train_result = variants(train, items, b6, oof_scores(items, frame), scores, thresholds, use_b6)
    for mode in modes:
        # Подменяем только оценки Services. Другие категории сохраняют ответы R3.2.
        mixed = oof_scores(items, extended, mode).fillna(scores)
        limits, _ = choose_rules(train, items, mixed, b6)
        service_thresholds[mode] = limits["Services"]
        print(mode, "Порог Services", limits["Services"], flush=True)
        if args.split == "val":
            train_result[mode] = answers(train, items, mixed, items["vertical"].map(limits))
    if args.split == "val":
        report(train, train_result)

    dialogs = pd.read_csv(args.data_dir / f"{args.split}.csv", dtype="string", keep_default_na=False)
    candidates = candidate_rows(dialogs, pattern=currency_pattern_v8)
    raw = pd.read_csv(args.scores, index_col="candidate_id", dtype={"chat_id": "string"}, keep_default_na=False)
    if ("p_none" in raw or not raw.index.equals(candidates.index)
            or not raw["chat_id"].equals(candidates["dialog"].map(dialogs["chat_id"]))
            or not raw["message_index"].equals(candidates["message_index"])):
        raise ValueError("Проверьте соответствие оценок R1 выборке")
    inputs = features(dialogs, candidates, raw["score"])
    full_inputs = inputs.join(interaction_features(dialogs, candidates))
    original = fit(frame, items["A"], "hist").predict_proba(inputs)[:, 1]
    new = fit(extended, items["A"], "hist").predict_proba(full_inputs)[:, 1]
    baseline = price_answers(dialogs, candidates, raw["score"], recover_scale=True)
    result = variants(dialogs, candidates, baseline, pd.Series(original, index=candidates.index),
                      pd.Series(new, index=candidates.index), thresholds, use_b6)
    service_rows = full_inputs["Services"].eq(1)
    for mode in modes:
        model = fit_variant(extended, items["A"], mode)
        subset = candidates.loc[service_rows]
        result[mode] = result["R3.2"].copy()
        if not subset.empty:
            p = pd.Series(model.predict_proba(full_inputs.loc[service_rows])[:, 1], index=subset.index)
            selected = answers(dialogs, subset, p, service_thresholds[mode])
            result[mode] = selected.where(dialogs["vertical"].eq("Services"), result["R3.2"])
    if args.split == "val":
        print("Val")
        report(dialogs, result)
    if args.output:
        output = dialogs[["chat_id"]].assign(target_price=result[args.version])
        output.to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
