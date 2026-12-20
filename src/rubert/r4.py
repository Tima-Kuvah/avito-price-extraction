"""R3.4 и R4. Контекст торга и вероятность предложения цены во всём диалоге."""

import argparse
import json
import re
from itertools import groupby
from pathlib import Path

import pandas as pd

from ..metrics import avito_scores
from ..ml import build_candidates, candidate_rows, load_train, price_answers
from ..prices import currency_pattern_v8
from .evaluate import read_oof
from .r3 import answers, features, fit
from .r3_experiments import choose_rules, interaction_features, oof_scores, report


ASK_BUDGET = re.compile(
    r"бюджет|рассчитыва|рассматриваете|какую сумм|какая сумм|какой цен|какую цен|почем|по чем|"
    r"предлагаете|за сколько|сколько готовы|сколько дадите|ваша цена|сколько (?:вы )?хотите|"
    r"предложите|ваше предложение"
)
ASK_DETAILS = re.compile(
    r"размер|площад|метров|количеств|сколько (?:человек|штук|будет)|какой (?:год|этаж|объем)|"
    r"адрес|телефон|во сколько|на какое"
)
BUYER = {
    "other_offer": re.compile(
        r"предлагал|предложил|предлагают|наш[её]л[аи]? |мне за |у других|в другом месте|дешевле|"
        r"конкурент|другой мастер|другие |ваши коллеги|берут |просили |мне (?:уже )?(?:дают|давали|сделали|насчитали|оценили)"
    ),
    "reject": re.compile(r"дорого|не готов|не могу|не подходит|не устраивает|много|перебор|дороже|слишком|не за |не потяну"),
    "correction": re.compile(
        r"ошиб|опечат|имел[аи]? в виду|перепут|поправ|неправильно|не ?верно|точнее|вс[её][ -]таки|"
        r"хотя бы|ну тогда|тогда за|не за |лучше за"
    ),
    "own_budget": re.compile(
        r"бюджет|у меня (?:всего|только|есть)|готов[аы]? (?:заплатить|дать|предложить|оплатить)|"
        r"рассчитыва|рассчит[аы]|могу (?:дать|предложить|заплатить)|заплачу|уступите|уложиться|договоримся|сойд[её]мся"
    ),
}


def language_features(dialogs, items, base):
    """Признаки конкретной реплики и общие признаки диалога без доступа к target."""
    rows, chats = {}, {}
    ordered = items.sort_values(["dialog", "message_index"])
    for dialog, group in groupby(ordered.itertuples(), key=lambda row: row.dialog):
        messages = json.loads(dialogs.at[dialog, "payload"])
        by_message = {}
        seller, buyer = [], []
        for index, message in enumerate(messages):
            text = message["text"].lower()
            if message["side"]:
                seller.append(text)
                continue
            buyer.append(text)
            before = " ".join(seller[-2:])
            by_message[index] = {
                "asked_budget": bool(ASK_BUDGET.search(before)),
                "asked_details": bool(ASK_DETAILS.search(before)),
                **{name: bool(pattern.search(text)) for name, pattern in BUYER.items()},
            }
        # Исправление в следующей реплике может отменять уже названную сумму.
        later = False
        for flags in reversed(by_message.values()):
            flags["later_correction"] = later
            later = later or flags["correction"]
        for row in group:
            rows[row.Index] = by_message[row.message_index]
        chats[dialog] = {
            "messages": len(messages), "buyer_messages": len(buyer),
            "seller_numbers": sum(len(currency_pattern_v8.findall(text)) for text in seller),
            "budget_request": any(ASK_BUDGET.search(text) for text in seller),
            **{name: any(pattern.search(text) for text in buyer) for name, pattern in BUYER.items()},
        }

    # Повтор того же фрагмента не считается вторым вариантом ответа.
    rank = base.groupby([items["dialog"], items["text"]]).max().sort_values(ascending=False)
    top = rank.groupby(level=0).max()
    second = rank.groupby(level=0).nth(1).droplevel(1).reindex(top.index, fill_value=0)
    gap = top - second
    local = pd.DataFrame.from_dict(rows, orient="index").reindex(items.index).astype(float)
    local["top_gap"] = items["dialog"].map(gap)
    # Диалоги без кандидатов всегда получают NONE и в классификации не участвуют.
    summary = pd.DataFrame.from_dict(chats, orient="index").astype(float)
    summary["max_score"] = top
    summary["second"] = second
    summary["gap"] = gap
    summary["distinct"] = rank.groupby(level=0).size()
    return local, summary


def make_inputs(dialogs, items, base):
    original = features(dialogs, items, base).join(interaction_features(dialogs, items))
    local, summary = language_features(dialogs, items, base)
    extended = original.join(local)
    columns = ["Goods", "Realty", "Services", "Transport", "scale", "currency", "count", "accepted",
               "seller_mentioned", "buyer_mentioned", "offer_words", "asked_budget", "asked_details"]
    summary = summary.join(extended[columns].groupby(items["dialog"]).max())
    return original, extended, summary


def dialog_probabilities(chats, labels, folds, check):
    """Оценки для обучающих диалогов получаем только на отложенных фолдах."""
    scores = pd.Series(index=chats.index, dtype=float)
    for fold in sorted(folds.unique()):
        held = folds.eq(fold)
        model = fit(chats.loc[~held], labels.loc[~held], "hist")
        scores.loc[held] = model.predict_proba(chats.loc[held])[:, 1]
    model = fit(chats, labels, "hist")
    other = pd.Series(model.predict_proba(check)[:, 1], index=check.index)
    return pd.concat([scores, other], verify_integrity=True)


def add_dialog_score(frame, items, probability):
    feature = items["dialog"].map(probability)
    if not feature.between(0, 1).all():
        raise ValueError("Нет вероятности предложения цены для части диалогов")
    return frame.assign(dialog_probability=feature)


def r4_oof(train, folds, items, frame, chats):
    """На каждом внешнем фолде обе ступени бустинга учатся без его ответов."""
    labels = train.loc[chats.index, "target"].ne("NONE")
    groups = folds.loc[chats.index]
    scores = pd.Series(index=items.index, dtype=float)
    chat_oof = pd.Series(index=chats.index, dtype=float)
    for fold in sorted(groups.unique()):
        check = groups.eq(fold)
        probability = dialog_probabilities(
            chats.loc[~check], labels.loc[~check], groups.loc[~check], chats.loc[check]
        )
        chat_oof.loc[check] = probability.loc[check]
        inputs = add_dialog_score(frame, items, probability)
        held = items["fold"].eq(fold)
        model = fit(inputs.loc[~held], items.loc[~held, "A"], "hist")
        scores.loc[held] = model.predict_proba(inputs.loc[held])[:, 1]
    return scores, chat_oof


def select(dialogs, items, scores, thresholds):
    limits = items["dialog"].map(dialogs["vertical"]).map(thresholds)
    if limits.isna().any() or not scores.between(0, 1).all():
        raise ValueError("Проверьте оценки и категории")
    return answers(dialogs, items, scores, limits)


def predict_split(path, score_path, models, thresholds):
    dialogs = pd.read_csv(path, dtype="string", keep_default_na=False)
    items = candidate_rows(dialogs, pattern=currency_pattern_v8)
    raw = pd.read_csv(score_path, index_col="candidate_id", dtype={"chat_id": "string"}, keep_default_na=False)
    if ("p_none" in raw or not raw.index.equals(items.index)
            or not raw["chat_id"].equals(items["dialog"].map(dialogs["chat_id"]))
            or not raw["message_index"].equals(items["message_index"])):
        raise ValueError("Файл оценок R1 не соответствует выборке")
    original, extended, chats = make_inputs(dialogs, items, raw["score"])
    probability = pd.Series(models["dialog"].predict_proba(chats)[:, 1], index=chats.index)
    frames = {"R3.2": original, "R3.4": extended, "R4": add_dialog_score(extended, items, probability)}
    predictions = {}
    for name, frame in frames.items():
        scores = pd.Series(models[name].predict_proba(frame)[:, 1], index=items.index)
        predictions[name] = select(dialogs, items, scores, thresholds[name])
    return dialogs, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--val-scores", type=Path, required=True)
    parser.add_argument("--test-scores", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.output) != bool(args.test_scores) or (args.output and args.output.exists()):
        parser.error("Для test нужны --test-scores и свободное имя --output")

    train, folds = load_train(args.data_dir)
    items = build_candidates(train, folds, pattern=currency_pattern_v8)
    base = read_oof(train, items, [args.runs / f"fold-{k}" for k in range(5)], epoch=10)
    original, extended, chats = make_inputs(train, items, base)
    b6 = price_answers(train, items, base, recover_scale=True)
    scores = {"R3.2": oof_scores(items, original), "R3.4": oof_scores(items, extended)}
    print("Считаем оценки классификатора диалогов по фолдам", flush=True)
    scores["R4"], chat_oof = r4_oof(train, folds, items, extended, chats)
    thresholds, predictions = {}, {}
    for name, score in scores.items():
        thresholds[name], _ = choose_rules(train, items, score, b6)
        print(name, thresholds[name], flush=True)
        predictions[name] = select(train, items, score, thresholds[name])
    print("Train, исследовательская оценка по фолдам")
    report(train, predictions)

    models = {
        "dialog": fit(chats, train.loc[chats.index, "target"].ne("NONE"), "hist"),
        "R3.2": fit(original, items["A"], "hist"),
        "R3.4": fit(extended, items["A"], "hist"),
        "R4": fit(add_dialog_score(extended, items, chat_oof), items["A"], "hist"),
    }
    val, results = predict_split(args.data_dir / "val.csv", args.val_scores, models, thresholds)
    print("Val")
    report(val, results)
    best = max(results, key=lambda name: avito_scores(val, results[name])["F1"].mean())
    print("Лучшая версия на val", best, flush=True)
    if args.output:
        test, result = predict_split(args.data_dir / "test.csv", args.test_scores, models, thresholds)
        test[["chat_id"]].assign(target_price=result[best]).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
