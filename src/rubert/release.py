"""Сохранение оценок R1 и воспроизведение основного решения R3.4."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import avito_scores
from ..ml import build_candidates, candidate_rows, load_train
from ..prices import currency_pattern_v8
from .evaluate import read_oof
from .r3 import fit
from .r3_experiments import interaction_features
from .r32_ensemble import THRESHOLDS, booster_inputs, predict_scores, read_fold


RELEASE = Path(__file__).resolve().parents[2] / "artifacts" / "r34"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_archive(test_path, release=RELEASE):
    """Вернуть путь к оценкам после проверки входных файлов и порогов."""
    meta = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    paths = {"train": test_path.parent / "train.csv", "val": test_path.parent / "val.csv", "test": test_path}
    for name, path in paths.items():
        if sha256(path) != meta["inputs"][name]:
            raise ValueError(f"{path} отличается от исходного CSV. Нужен исходный порядок строк и кандидатов.")
    archive = release / "scores.npz"
    if sha256(archive) != meta["scores_sha256"] or meta["thresholds"] != THRESHOLDS:
        raise ValueError("Оценки или пороги не совпадают с зафиксированной версией")
    return archive


def reproduce(test_path, test, release=RELEASE, *, validate=False):
    """Восстанавливаем признаки из исходных CSV, из архива берём только вероятности R1."""
    archive = checked_archive(test_path, release)
    train, folds = load_train(test_path.parent)
    items = build_candidates(train, folds, pattern=currency_pattern_v8)
    with np.load(archive, allow_pickle=False) as scores:
        base = pd.Series(scores["train_oof"], index=items.index)
        test_scores = scores["test"]
        if validate:
            val_scores = scores["val"]
    context = interaction_features(train, items)
    frame = booster_inputs(train, items, base, context, "R3.4")
    model = fit(frame, items["A"], "hist")
    if validate:
        val = pd.read_csv(test_path.parent / "val.csv", dtype="string", keep_default_na=False)
        prediction = apply_booster(model, val, val_scores)
        f1 = avito_scores(val, prediction)["F1"]
        print(f1.round(5).to_string(), f"\nMacro-F1 {f1.mean():.7f}")
    return apply_booster(model, test, test_scores)


def apply_booster(model, dialogs, scores):
    candidates = candidate_rows(dialogs, pattern=currency_pattern_v8)
    parts = [pd.Series(row, index=candidates.index) for row in scores]
    return predict_scores(model, dialogs, candidates, parts, "R3.4")


def infer(dialogs, candidates, folders):
    """Сортировка по длине уменьшает объём дополнения батчей на CPU."""
    import torch
    from .data import candidate_texts
    from .predict import ensemble_scores

    inputs = candidates.assign(input=candidate_texts(dialogs, candidates))
    ordered = inputs.loc[inputs.input.str.len().sort_values().index]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for folder in folders:
        scores = ensemble_scores(ordered, [folder / "best"], 16, device)
        yield scores.reindex(candidates.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--scores-dir", type=Path, help="Готовые r3-test-fold*.csv и r3-val-fold*.csv")
    parser.add_argument("--output", type=Path, required=True, help="Новая папка для архива и манифеста")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Для сохранения оценок укажите новую папку")
    folders = [args.runs / f"fold-{k}" for k in range(5)]
    weights = []
    for k, folder in enumerate(folders):
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        best = json.loads((folder / "best_epoch.json").read_text(encoding="utf-8"))
        if config["fold"] != k or config.get("services_head") or config.get("ranking") or config["smoke"]:
            parser.error(f"Ожидался обычный R1 в {folder}")
        weights.append({
            "fold": k, "epoch": best["epoch"], "model": config["model"], "revision": config["revision"],
            "files": {p.name: sha256(p) for p in sorted((folder / "best").iterdir()) if p.is_file()},
            "oof_sha256": sha256(folder / "scores_10.csv"),
        })
    train, folds = load_train(args.data_dir)
    items = build_candidates(train, folds, pattern=currency_pattern_v8)
    oof = read_oof(train, items, folders, epoch=10)
    arrays = {"train_oof": oof.to_numpy(dtype=float)}
    for split in ("val", "test"):
        dialogs = pd.read_csv(args.data_dir / f"{split}.csv", dtype="string", keep_default_na=False)
        candidates = candidate_rows(dialogs, pattern=currency_pattern_v8)
        if args.scores_dir:
            parts = [read_fold(args.scores_dir / f"r3-{split}-fold{k}.csv", dialogs, candidates) for k in range(5)]
        else:
            parts = list(infer(dialogs, candidates, folders))
        if not all(p.between(0, 1).all() for p in parts):
            raise ValueError("Некорректные вероятности R1")
        arrays[split] = np.stack(parts)
    args.output.mkdir(parents=True)
    archive = args.output / "scores.npz"
    np.savez_compressed(archive, **arrays)
    meta = {
        "version": "R3.4", "run": args.runs.name, "oof_epoch": 10, "thresholds": THRESHOLDS,
        "weights": weights, "scores_sha256": sha256(archive),
        "inputs": {name: sha256(args.data_dir / f"{name}.csv") for name in ("train", "val", "test")},
    }
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Сохранено", args.output)


if __name__ == "__main__":
    main()
