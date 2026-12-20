"""Локальная сборка переносимого запуска R1.1 для одной GPU."""

import argparse
import json
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .data import REVISION, encode_examples, load_tokenizer, prepare_fold


def write_cv_examples(path, data_dir, ranking=False, services_head=False):
    """Каждый кандидат хранится один раз. Разбиение делаем по фолду диалога."""
    from ..ml import build_candidates, load_train
    from ..prices import currency_pattern_v8
    from .data import candidate_texts

    dialogs, folds = load_train(data_dir)
    items = build_candidates(dialogs, folds, pattern=currency_pattern_v8)
    inputs = candidate_texts(dialogs, items).to_frame("input")
    inputs["vertical"] = items["vertical"]
    tokenizer = load_tokenizer()
    tokenizer.save_pretrained(path / "tokenizer")
    data = {
        "revision": REVISION, "fold": "all", "max_length": 256,
        "examples": encode_examples(inputs, tokenizer, 256, services_head),
    }
    (path / "examples.json").write_text(json.dumps(data), encoding="utf-8")
    dialogs[["chat_id", "vertical", "target"]].assign(fold=folds).to_csv(
        path / "dialogs.csv", index_label="row_id",
    )
    items[["dialog", "message_index", "text", "scale", "value"]].to_csv(
        path / "items.csv", index_label="candidate_id",
    )
    for fold in range(5):
        learn, check, held_out, candidates = read_examples(path, fold, 256)
        mask = items["fold"].eq(fold)
        labels = items.loc[~mask, "B"].dropna().astype(int).tolist()
        assert [x["labels"] for x in learn] == labels
        assert candidates.index.equals(items.index[mask])
        assert held_out.index.equals(dialogs.index[folds.eq(fold)])
        if not ranking:
            print(f"Фолд {fold}: обучение {len(learn)}, проверка {len(check)}", flush=True)
    if ranking:
        print(f"R2: подготовлено {len(items)} вхождений для пяти возможных разбиений")


def write_examples(path, data_dir, fold, services_head=False, extended=False):
    train, dialogs, items = prepare_fold(data_dir, fold, extended)
    tokenizer = load_tokenizer()
    tokenizer.save_pretrained(path / "tokenizer")
    data = {
        "revision": REVISION, "fold": fold, "max_length": 256,
        "learn": encode_examples(train, tokenizer, 256, services_head, extended),
        "check": encode_examples(items, tokenizer, 256, services_head, extended),
    }
    (path / "examples.json").write_text(json.dumps(data), encoding="utf-8")
    # Для метрики достаточно эталона и цен. Полные переписки и test не переносим.
    dialogs[["chat_id", "vertical", "target"]].to_csv(path / "dialogs.csv", index_label="row_id")
    items[["dialog", "message_index", "text", "scale", "value"]].to_csv(
        path / "items.csv", index_label="candidate_id",
    )
    print("Обучение", len(train), "Проверка", len(items), "Диалогов", len(dialogs))


def read_tables(path, max_length):
    data = json.loads((path / "examples.json").read_text(encoding="utf-8"))
    if data["revision"] != REVISION or data["max_length"] != max_length:
        raise ValueError("Версия токенизатора, фолд или длина не совпадают с пакетом")
    dialogs = pd.read_csv(
        path / "dialogs.csv", index_col="row_id", keep_default_na=False,
        dtype={"chat_id": "string", "target": "string", "vertical": "string"},
    )
    items = pd.read_csv(
        path / "items.csv", index_col="candidate_id", keep_default_na=False,
        dtype={"text": "string", "scale": "string"}, converters={"value": Decimal},
    )
    if not items["dialog"].isin(dialogs.index).all():
        raise ValueError("У кандидата нет диалога")
    return data, dialogs, items


def read_all(path, max_length):
    data, dialogs, items = read_tables(path, max_length)
    if data["fold"] != "all" or len(data["examples"]) != len(items):
        raise ValueError("Для R2 нужны все вхождения из пакета --ranking")
    return data["examples"], dialogs, items


def read_examples(path, fold, max_length):
    data, dialogs, items = read_tables(path, max_length)
    if data["fold"] not in (fold, "all"):
        raise ValueError("Фолд не совпадает с пакетом")
    if data["fold"] == "all":
        if fold not in range(5) or len(data["examples"]) != len(items):
            raise ValueError("Неверный фолд или размер пакета")
        held_out = dialogs["fold"].eq(fold)
        mask = items["dialog"].isin(dialogs.index[held_out])
        targets = items["dialog"].map(dialogs["target"])
        positive = items["text"].eq(targets)
        labeled = positive | targets.eq("NONE")
        learn = [dict(data["examples"][i], labels=int(positive.at[i]))
                 for i in items.index[labeled & ~mask]]
        check = [data["examples"][i] for i in items.index[mask]]
        return learn, check, dialogs.loc[held_out], items.loc[mask]
    if len(data["check"]) != len(items) or not items["dialog"].isin(dialogs.index).all():
        raise ValueError("Нарушена связь кандидатов с диалогами")
    return data["learn"], data["check"], dialogs, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fold", type=int, choices=range(5), default=0)
    mode.add_argument("--cv", action="store_true", help="Пять фолдов, R1 — 10 эпох, R2 — 6 эпох")
    mode.add_argument("--compare", action="store_true", help="R1, R2, R1-S и R2-S на фолде 0 по три эпохи")
    parser.add_argument("--ranking", action="store_true", help="Ранжирование R2")
    parser.add_argument("--extended", action="store_true", help="R1-S с суммой и соседними репликами покупателя")
    parser.add_argument("--services-head", action="store_true",
                        help="Отдельная голова Services, с --cv по 6 эпох на фолд")
    args = parser.parse_args()
    if args.extended:
        if args.cv or args.compare or args.ranking:
            parser.error("--extended предназначен для одного фолда R1-S")
        args.services_head = True
    if args.compare and (args.ranking or args.services_head):
        parser.error("--compare уже включает обе задачи и оба варианта головы")
    root = Path(__file__).resolve().parents[2]
    output = root / "runs" / ("r1_gpu.pyz" if args.fold == 0 else f"r1_gpu_fold{args.fold}.pyz")
    if args.cv:
        output = root / "runs" / "r1_cv10.pyz"
    if args.ranking:
        output = root / "runs" / ("r2_cv6.pyz" if args.cv else f"r2_fold{args.fold}.pyz")
    if args.services_head:
        version = "r2s" if args.ranking else "r1s"
        suffix = "cv6" if args.cv else f"fold{args.fold}"
        output = root / "runs" / f"{version}_{suffix}.pyz"
    if args.compare:
        output = root / "runs" / "compare_fold0.pyz"
    if args.extended:
        output = root / "runs" / f"r1s_extended_fold{args.fold}.pyz"
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        prepared = folder / "prepared"
        prepared.mkdir()
        if args.compare:
            write_cv_examples(prepared, args.data_dir, ranking=True, services_head=True)
        elif args.cv or args.ranking:
            write_cv_examples(prepared, args.data_dir, args.ranking, args.services_head)
        else:
            write_examples(prepared, args.data_dir, args.fold, args.services_head, args.extended)
            read_examples(prepared, args.fold, 256)
        with ZipFile(folder / output.name, "w", compression=ZIP_DEFLATED) as archive:
            if args.compare:
                archive.writestr("compare.json", json.dumps({"fold": 0, "epochs": 3}))
            if args.services_head:
                archive.writestr("services.json", json.dumps({
                    "extended": args.extended,
                    "fold": "all" if args.cv else args.fold, "epochs": 6 if args.cv else 3, "patience": 2,
                }))
            if args.ranking:
                archive.writestr("ranking.json", json.dumps({"fold": "all" if args.cv else args.fold, "epochs": 6 if args.cv else 3}))
            archive.write(root / "scripts" / "gpu_run.py", "__main__.py")
            archive.write(root / "requirements-gpu.txt", "requirements-gpu.txt")
            for name in ("__init__", "metrics", "ml", "prices", "splits",
                         "rubert/__init__", "rubert/data", "rubert/train", "rubert/bundle", "rubert/ranking",
                         "rubert/heads"):
                archive.write(root / f"src/{name}.py", f"src/{name}.py")
            for file in prepared.rglob("*"):
                if file.is_file():
                    archive.write(file, file.relative_to(folder).as_posix())
        (folder / output.name).replace(output)
    print("Приватный файл для переноса", output)


if __name__ == "__main__":
    main()
