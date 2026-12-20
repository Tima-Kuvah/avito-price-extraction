"""Оценка посимвольного совпадения цен по категориям."""

import pandas as pd

VERTICALS = {"Goods", "Realty", "Transport", "Services"}


def avito_scores(table, predictions, *, require_all=True):
    """Считает метрики по категориям для Series предсказаний с индексом table."""
    if not predictions.index.equals(table.index):
        raise ValueError("Индексы предсказаний и таблицы должны совпадать")
    if predictions.isna().any() or predictions.str.strip().eq("").any():
        raise ValueError("Пустой ответ недопустим. Для отсутствующей цены верни NONE")

    if table["vertical"].isna().any():
        raise ValueError("У части диалогов отсутствует категория")
    if require_all and set(table["vertical"]) != VERTICALS:
        raise ValueError("Для Macro-F1 нужны все четыре категории Авито")

    target = table["target"]
    predicted_price = predictions != "NONE"
    true_price = target != "NONE"
    exact_match = predicted_price & (predictions == target)

    # Сумма значений True даёт число диалогов, где условие выполнено.
    flags = pd.DataFrame({"P": predicted_price, "T": true_price, "C": exact_match})
    scores = flags.groupby(table["vertical"]).sum()

    p, t, c = scores["P"], scores["T"], scores["C"]
    if (p + t == 0).any():
        raise ValueError("F1 не определён для категории без цен и предсказаний")

    # При нулевом знаменателе Precision или Recall не определены.
    scores["Precision"] = c / p.where(p > 0)
    scores["Recall"] = c / t.where(t > 0)
    scores["F1"] = 2 * c / (p + t)
    return scores
