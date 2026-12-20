"""Общие функции для экспериментов с кандидатами v7 и v8 в блокнотах 03–04."""

import json
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .prices import currency_pattern_v7, currency_pattern_v8, extract_candidates
from .splits import assign_folds, prepare_train


B43_C = 10.0


def load_clean_train(data_dir):
    """Из val используем только исходные диалоги для проверки пересечений."""
    def read_chats(filename):
        return pd.read_csv(data_dir / filename, dtype="string", keep_default_na=False, encoding="utf-8")

    return prepare_train(read_chats("train.csv"), read_chats("val.csv"))


def load_train(data_dir):
    """Разбиение для экспериментов в блокнотах."""
    train = load_clean_train(data_dir)
    return train, assign_folds(train, n_splits=5, seed=42)


def mask_context(message, candidate=None, *, pattern=currency_pattern_v7):
    """Скрываем числа. В соседних репликах все числа получают маркер [NUM]."""
    def replace_number(match):
        is_current = candidate is not None and match.start() == candidate.start
        marker = "[CAND]" if is_current else "[NUM]"
        # Заменяем только числовую часть совпадения.
        left, right = match.span("number")
        return message[match.start():left] + marker + message[right:match.end()]

    return pattern.sub(replace_number, message)


def candidate_rows(table, *, pattern):
    """Извлекаем кандидатов без обращения к разметке."""
    rows = []
    for chat in table.itertuples():
        messages = json.loads(chat.payload)
        for item in extract_candidates(chat.payload, pattern):
            message = messages[item.message_index]["text"]
            rows.append({
                "dialog": chat.Index,
                "message_index": item.message_index,
                "context": mask_context(message, item, pattern=pattern),
                "text": item.text,
                "value": item.value,
                "scale": item.scale,
            })

    return pd.DataFrame(rows, columns=["dialog", "message_index", "context", "text", "value", "scale"])


def build_candidates(train, folds=None, *, pattern=currency_pattern_v7):
    """Сохраняем каждое вхождение, фолд его диалога и метки для схем A и B."""
    candidates = candidate_rows(train, pattern=pattern)
    if folds is not None:
        candidates["fold"] = candidates["dialog"].map(folds)
        assert candidates["fold"].notna().all()
    candidates["vertical"] = candidates["dialog"].map(train["vertical"])
    target = candidates["dialog"].map(train["target"])
    matches = candidates["text"].eq(target)
    candidates["A"] = matches.astype("Int64")
    candidates["B"] = candidates["A"].where(matches | target.eq("NONE"))

    assert not candidates["context"].str.contains(r"\d").any()
    assert candidates["context"].str.count(r"\[CAND\]").eq(1).all()
    return candidates


def neighboring_messages(messages, index, *, pattern=currency_pattern_v7):
    """Ищем ближайшие реплики каждого автора с обеих сторон текущего сообщения."""
    result = {}
    for direction, step in [("prev", -1), ("next", 1)]:
        stop = -1 if step == -1 else len(messages)
        for role, side in [("seller", True), ("buyer", False)]:
            key = f"{direction}_{role}"
            result[key] = ""
            for position in range(index + step, stop, step):
                message = messages[position]
                if message["side"] == side:
                    result[key] = mask_context(message["text"], pattern=pattern)
                    break
    return result


def collect_neighbors(train, candidates, *, pattern=currency_pattern_v7):
    """Все кандидаты из одной реплики получают одинаковых соседей."""
    rows = {}
    for dialog, group in candidates.groupby("dialog", sort=False):
        messages = json.loads(train.at[dialog, "payload"])
        for index in group["message_index"].unique():
            assert not messages[index]["side"]
            rows[dialog, index] = neighboring_messages(messages, index, pattern=pattern)

    contexts = [rows[row.dialog, row.message_index] for row in candidates.itertuples()]
    return pd.DataFrame(contexts, index=candidates.index)


def make_word_tfidf():
    return TfidfVectorizer(
        token_pattern=r"(?u)\[\w+\]|\w+|[^\w\s]",
        ngram_range=(1, 3),
        min_df=2,
    )


def make_model(use_vertical=False):
    vectorizer = make_word_tfidf()
    features = vectorizer
    if use_vertical:
        features = ColumnTransformer([
            ("text", vectorizer, "context"),
            ("category", OneHotEncoder(handle_unknown="ignore"), ["vertical"]),
        ])
    return make_pipeline(features, LogisticRegression(max_iter=500, random_state=42))


def make_amount_model(amount_columns, char_range=None, neighbor_columns=()):
    # Берём тот же TF-IDF и ту же логистическую регрессию, что в B.
    base = make_model()
    blocks = [
        ("text", base[0], "context"),
        ("amount", "passthrough", amount_columns),
    ]
    if char_range is not None:
        char_tfidf = TfidfVectorizer(analyzer="char", ngram_range=char_range, min_df=2)
        blocks.append(("chars", char_tfidf, "context"))

    # В B4 у каждой позиции свой словарь, обучаемый внутри фолда.
    for column in neighbor_columns:
        blocks.append((column, make_word_tfidf(), column))

    return make_pipeline(ColumnTransformer(blocks), base[-1])


def make_amount_inputs(candidates):
    inputs = candidates[["context", "value"]].copy()
    inputs["value"] = np.log10(1 + inputs["value"].astype(float))
    assert np.isfinite(inputs["value"]).all()
    return inputs


def predict_oof(candidates, label, use_vertical=False, weights=None):
    """Оценки A, B или B1 на отложенных диалогах каждого фолда."""
    inputs = candidates[["context", "vertical"]] if use_vertical else candidates["context"]
    scores = pd.Series(np.nan, index=candidates.index)
    for fold in sorted(candidates["fold"].unique()):
        holdout = candidates["fold"].eq(fold)
        learn = ~holdout & candidates[label].notna()

        model = make_model(use_vertical)
        model.fit(inputs.loc[learn], candidates.loc[learn, label].astype(int))
        # Для сравнения B и B1 сохраняем веса по именам признаков.
        if weights is not None:
            names = model[0].get_feature_names_out()
            weights[fold] = pd.Series(model[-1].coef_[0], index=names)

        scores.loc[holdout] = model.predict_proba(inputs.loc[holdout])[:, 1]

    assert scores.between(0, 1).all()
    return scores


def predict_log_value(candidates, char_range=None, by_vertical=False, neighbors=None):
    """Оценки и диагностика моделей с логарифмом суммы на тех же фолдах."""
    inputs = make_amount_inputs(candidates)
    neighbor_columns = []
    if neighbors is not None:
        neighbor_columns = neighbors.columns
        assert neighbors.index.equals(candidates.index)
        inputs = inputs.join(neighbors)

    amount_columns = ["value"]
    if by_vertical:
        # К общему логарифму добавляем четыре взаимодействия с категорией.
        for vertical in ["Goods", "Realty", "Services", "Transport"]:
            column = "log_" + vertical
            inputs[column] = inputs["value"].where(candidates["vertical"].eq(vertical), 0.0)
            amount_columns.append(column)
        assert np.allclose(inputs[amount_columns[1:]].sum(axis=1), inputs["value"])

    scores = pd.Series(np.nan, index=candidates.index)
    diagnostics = []

    for fold in sorted(candidates["fold"].unique()):
        holdout = candidates["fold"].eq(fold)
        learn = ~holdout & candidates["B"].notna()

        model = make_amount_model(amount_columns, char_range, neighbor_columns)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(inputs.loc[learn], candidates.loc[learn, "B"].astype(int))

        for warning in caught:
            if not issubclass(warning.category, ConvergenceWarning):
                warnings.warn(warning.message)
        diagnostics.append({
            "Фолд": fold,
            "Итераций": model[-1].n_iter_[0],
            "Проблема сходимости": any(issubclass(w.category, ConvergenceWarning) for w in caught),
        })
        if by_vertical:
            positions = model[0].output_indices_["amount"]
            weights = model[-1].coef_[0, positions]
            diagnostics[-1].update(dict(zip(amount_columns, weights)))
        scores.loc[holdout] = model.predict_proba(inputs.loc[holdout])[:, 1]

    assert scores.between(0, 1).all()
    return scores, pd.DataFrame(diagnostics).set_index("Фолд")


def select_answers(train, candidates, scores, threshold):
    """Берём максимальную прошедшую порог сумму или NONE для каждого диалога."""
    accepted = candidates.loc[scores >= threshold]
    ranked = accepted.sort_values("value", ascending=False, kind="stable")
    best = ranked.drop_duplicates("dialog").set_index("dialog")["text"]
    return best.reindex(train.index, fill_value="NONE")


def restore_scale(items):
    """Восстанавливаем разрядность относительно исходного максимума в диалоге."""
    result = items.copy()
    reference = items.groupby("dialog")["value"].transform("max")
    eligible = items["scale"].eq("") & items["value"].gt(0) & items["value"].lt(reference)
    for factor in (1_000, 1_000_000):
        restored = items.loc[eligible, "value"] * factor
        limit = reference.loc[eligible]
        # Превышение до 25% включительно. Сравниваем без округления Decimal.
        fits = (restored > limit) & (4 * restored <= 5 * limit)
        selected = fits.index[fits]
        result.loc[selected, "value"] = restored.loc[selected]
    return result


def predict_b6(train, test):
    """B6 уточняет суммы только у кандидатов, прошедших фильтр B4.3."""
    return predict_b43_v8(train, test, recover_scale=True)


def local_context(context):
    """По три слова с каждой стороны кандидата. [NUM] занимает одну позицию."""
    left, marker, right = context.partition("[CAND]")
    pattern = r"\[NUM\]|\w+"
    return " ".join(re.findall(pattern, left)[-3:] + [marker] + re.findall(pattern, right)[:3])


def model_inputs(items, neighbors, *, use_local=False):
    inputs = make_amount_inputs(items).join(neighbors[["prev_seller", "next_seller"]])
    if use_local:
        inputs["local"] = items["context"].map(local_context)
    return inputs


def make_price_model(*, use_local=False):
    columns = ["prev_seller", "next_seller"]
    model = make_amount_model(["value"], char_range=(3, 5), neighbor_columns=columns)
    if use_local:
        # Добавляем отдельную матрицу TF-IDF к готовым признакам B4.3.
        features = ColumnTransformer([
            ("base", model[0], ["context", "value", *columns]),
            ("local", make_word_tfidf(), "local"),
        ])
        model = make_pipeline(features, model[-1])
    model[-1].set_params(alpha=1 / B43_C)
    return model


def price_answers(table, items, scores, *, recover_scale=False):
    threshold = 0.5
    if recover_scale:
        items = restore_scale(items.loc[scores >= threshold])
        scores = scores.loc[items.index]
    return select_answers(table, items, scores, threshold)


def predict_b43_v8(train, test, *, recover_scale=False, use_local=False):
    """B4.3 и варианты с локальным контекстом и восстановлением разрядности."""
    def features(table, items):
        neighbors = collect_neighbors(table, items, pattern=currency_pattern_v8)
        return model_inputs(items, neighbors, use_local=use_local)

    items = candidate_rows(test, pattern=currency_pattern_v8)
    if items.empty:
        return pd.Series("NONE", index=test.index, dtype="string")

    candidates = build_candidates(train, pattern=currency_pattern_v8)
    learn = candidates["B"].notna()
    model = make_price_model(use_local=use_local)
    model.fit(features(train, candidates).loc[learn], candidates.loc[learn, "B"].astype(int))
    scores = pd.Series(model.predict_proba(features(test, items))[:, 1], index=items.index)
    return price_answers(test, items, scores, recover_scale=recover_scale)


def error_counts(table, predictions):
    """Разбиваем предсказания на четыре группы, исключая верные NONE."""
    target = table["target"]
    has_price = target.ne("NONE")
    summary = {}
    for name, pred in predictions.items():
        pred = pred.loc[table.index]
        returned = pred.ne("NONE")
        correct = pred.eq(target)
        summary[name] = {
            "Точная цена": (has_price & correct).sum(),
            "Ложная цена при NONE": (~has_price & returned).sum(),
            "Пропуск": (has_price & ~returned).sum(),
            "Неверный фрагмент": (has_price & returned & ~correct).sum(),
        }
    return pd.DataFrame(summary)
