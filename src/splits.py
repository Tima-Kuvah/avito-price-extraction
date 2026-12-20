"""Подготовка train для локальной оценки. Исходные DataFrame не меняются."""

import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def dialogue_key(payload):
    """Сохраняем авторов, порядок и границы реплик. Нормализуем регистр и пробелы."""
    return tuple(
        (msg["side"], " ".join(msg["text"].lower().split()))
        for msg in json.loads(payload)
    )


def prepare_train(train, val):
    """Удаляем полные повторы, спорные группы и пересечения с val."""
    clean = train.drop_duplicates().copy()
    groups = clean["payload"].map(dialogue_key)
    conflicts = clean.groupby(groups, sort=False)["target"].transform("nunique") > 1
    overlap = groups.isin(val["payload"].map(dialogue_key))
    return clean.loc[~conflicts & ~overlap].reset_index(drop=True)


def assign_folds(clean, n_splits=5, seed=42):
    """Все копии диалога и все его будущие кандидаты попадают в одну часть."""
    groups = clean["payload"].map(dialogue_key)
    group_ids, _ = pd.factorize(groups)
    has_price = clean["target"].ne("NONE")
    strata = clean["vertical"] + "_" + has_price.astype(str)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = pd.Series(-1, index=clean.index, name="fold")
    for fold, (_, holdout) in enumerate(splitter.split(clean, strata, group_ids)):
        folds.iloc[holdout] = fold
    return folds
