"""Выбор между двумя лучшими разными фрагментами после R3.4."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .r3_experiments import oof_scores


PAIR_COLUMNS = [
    "logit", "amount", "scale", "currency", "round", "repeats", "after",
    "same_message", "last_in_message", "b6_winner", "seller_mentioned",
    "buyer_mentioned", "offer_words", "question", "asked_budget", "asked_details",
    "other_offer", "reject", "correction", "own_budget", "later_correction",
]


def pair_inputs(items, scores, frame):
    """По одному сравнению на диалог. Повторы одного ответа не конкурируют."""
    ranked = items.assign(prob=scores, idx=items.index).sort_values(
        "prob", ascending=False, kind="stable"
    ).drop_duplicates(["dialog", "text"])
    first = ranked.drop_duplicates("dialog").set_index("dialog")
    second = ranked[ranked.duplicated("dialog")].drop_duplicates("dialog").set_index("dialog")
    first = first.loc[second.index]

    def side(rows):
        x = frame.loc[rows.idx, PAIR_COLUMNS].set_axis(rows.index).copy()
        x["prob"] = rows.prob
        x["ord"] = rows.idx
        x["age"] = rows.message_index
        return x

    left, right = side(first), side(second)
    delta = left - right
    delta["age"] = np.sign(delta.age)
    delta["ord"] = np.sign(delta.ord)
    delta["amount_sign"] = np.sign(delta.amount)
    delta["same_msg"] = left.age.eq(right.age).astype(float)
    # Разница десятичных логарифмов около 3 соответствует множителю около 1000.
    delta["magnitude"] = np.sign(delta.amount) * np.isclose(delta.amount.abs(), 3, atol=0.12)
    delta["adjusted"] = delta.amount - 3 * delta.magnitude
    delta["more"] = np.sign(delta.adjusted)
    delta["p1"] = first.prob
    delta["p2"] = second.prob
    delta["time"] = (left.age - right.age).abs()
    delta["same_value"] = delta.amount.eq(0).astype(float)
    delta["fraction"] = np.sign(delta.amount) * delta.amount.abs().lt(0.2)
    return delta, first.text, second.text


def train_pair_model(train, items, frame):
    # Порядок пары определяем по оценкам, полученным на отложенных фолдах.
    scores = oof_scores(items, frame)
    x, first, second = pair_inputs(items, scores, frame)
    target = train.target.reindex(x.index)
    swap = second.eq(target)
    labeled = first.eq(target) | swap
    return HistGradientBoostingClassifier(
        max_iter=70, max_leaf_nodes=5, min_samples_leaf=40, learning_rate=0.07,
        random_state=42, early_stopping=False, l2_regularization=3,
    ).fit(x.loc[labeled], swap.loc[labeled].astype(int))


def rerank(model, items, scores, mean_inputs, predictions):
    """Сохраняем решение NONE и заменяем только уверенно проигравшего лидера."""
    x, _, second = pair_inputs(items, scores, mean_inputs)
    if x.empty:
        return predictions
    probability = pd.Series(model.predict_proba(x)[:, 1], index=x.index)
    change = x.index[probability.gt(0.60) & predictions.loc[x.index].ne("NONE")]
    result = predictions.copy()
    result.loc[change] = second.loc[change]
    return result
