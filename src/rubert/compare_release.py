"""Сравнение этапов R1–R3.4 на одних и тех же оценках пяти RuBERT."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..ml import build_candidates, candidate_rows, load_train, price_answers
from ..prices import currency_pattern_v8
from .r3 import answers, features, fit
from .r3_experiments import interaction_features, report
from .r32_ensemble import THRESHOLDS, booster_inputs, predict_scores
from .release import checked_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    data = parser.parse_args().data_dir
    archive = checked_archive(data / "test.csv")
    train, folds = load_train(data)
    items = build_candidates(train, folds, pattern=currency_pattern_v8)
    val = pd.read_csv(data / "val.csv", dtype="string", keep_default_na=False)
    candidates = candidate_rows(val, pattern=currency_pattern_v8)
    with np.load(archive, allow_pickle=False) as scores:
        oof = pd.Series(scores["train_oof"], index=items.index)
        parts = [pd.Series(row, index=candidates.index) for row in scores["val"]]

    # Диагностика выбора максимума на отложенных диалогах train.
    accepted = items.loc[oof.ge(0.5)].groupby("dialog").size()
    errors = price_answers(train, items, oof, recover_scale=True).ne(train.target)
    for n in (1, 2):
        ids = accepted.index[accepted.eq(n)]
        print(f"R1+B6, OOF, кандидатов {n}, ошибок {errors.loc[ids].sum()} из {len(ids)}")

    mean = sum(parts) / len(parts)
    result = {
        "R1": price_answers(val, candidates, mean),
        "R1+B6": price_answers(val, candidates, mean, recover_scale=True),
    }
    train_context = interaction_features(train, items)
    val_context = interaction_features(val, candidates)
    limits = candidates.dialog.map(val.vertical).map(THRESHOLDS)
    for version in ("R3", "R3.1", "R3.4"):
        if version == "R3":
            learn = features(train, items, oof)
            check = features(val, candidates, mean)
        else:
            learn = booster_inputs(train, items, oof, train_context, version)
            check = booster_inputs(val, candidates, mean, val_context, version)
        model = fit(learn, items["A"], "hist")
        p = pd.Series(model.predict_proba(check)[:, 1], index=candidates.index)
        if version != "R3.4":
            result[version] = answers(val, candidates, p, 0.35)
        if version == "R3.1":
            result["R3.2"] = answers(val, candidates, p, limits)
        if version != "R3":
            name = "R3.2" if version == "R3.1" else version
            if name == "R3.4":
                result["R3.4, до"] = answers(val, candidates, p, limits)
            result[name + ", после"] = predict_scores(model, val, candidates, parts, name)
    print("Val. До и после обозначают момент усреднения относительно бустинга.")
    report(val, result)


if __name__ == "__main__":
    main()
