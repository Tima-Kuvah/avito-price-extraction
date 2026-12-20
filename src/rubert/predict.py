"""Предсказания R1 или R2 из одной или нескольких локальных папок с весами."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BertForSequenceClassification, DataCollatorWithPadding

from ..ml import candidate_rows, price_answers
from ..prices import currency_pattern_v8
from .data import MARKERS, candidate_texts, encode_examples
from . import ranking
from .heads import BertWithServicesHead
from .train import predict_logits, predict_scores


def checkpoint_info(folder, allow_smoke):
    """Поддерживаем и старые запуски с параметрами в родительской папке."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if "r1_max_length" in config:
        length = config["r1_max_length"]
        smoke = config["r1_smoke"]
    else:
        run = json.loads((folder.parent / "config.json").read_text(encoding="utf-8"))
        length = run["max_length"]
        smoke = run["smoke"]
    if smoke and not allow_smoke:
        raise ValueError(f"{folder} содержит пробные веса. Для проверки добавьте --allow-smoke")
    if not 3 <= length <= 512:
        raise ValueError("Недопустимая длина входа в параметрах модели")
    return length


def score_checkpoint(folder, items, batch_size, device, max_length):
    # У RuBERT токенизация WordPiece. Поправка для Mistral здесь неприменима.
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, fix_mistral_regex=False)
    for marker in MARKERS:
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
            raise ValueError(f"В токенизаторе отсутствует маркер {marker}")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    services_head = config.get("services_head", False)
    model_class = BertWithServicesHead if services_head else BertForSequenceClassification
    model = model_class.from_pretrained(folder, local_files_only=True)
    if model.config.num_labels != 2 or model.config.vocab_size != len(tokenizer):
        raise ValueError("Проверьте размер словаря и число классов модели")
    loader = DataLoader(
        encode_examples(items, tokenizer, max_length, services_head, config.get("extended", False)),
        batch_size=batch_size, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer),
    )
    if getattr(model.config, "rubert_task", "R1") == "R2":
        logits = predict_logits(model.to(device), loader, device)
        return ranking.rank_scores(logits, items)[0]
    return predict_scores(model.to(device), loader, items.index, device)


def ensemble_scores(items, folders, batch_size, device, allow_smoke=False):
    # В памяти держим одну модель. Все модели оценивают одни и те же вхождения.
    total = None
    for folder in folders:
        max_length = checkpoint_info(folder, allow_smoke)
        if not items.empty:
            print("Загрузка модели", folder, flush=True)
            scores = score_checkpoint(folder, items, batch_size, device, max_length)
            if total is None:
                total = scores
            elif isinstance(total, pd.DataFrame) != isinstance(scores, pd.DataFrame):
                raise ValueError("Оценки R1 и R2 имеют разный смысл. Выберите модели одного типа")
            else:
                total += scores
    if total is None:
        return pd.Series(index=items.index, dtype=float)
    return total / len(folders)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_csv", type=Path)
    parser.add_argument("--models", nargs="+", required=True, type=Path,
                        help="Папки best или final с весами и токенизатором")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--scores", type=Path, help="Дополнительно сохранить оценки кандидатов")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--recover-scale", action="store_true", help="Применить правило B6")
    parser.add_argument("--allow-smoke", action="store_true", help="Разрешить пробные веса")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Размер батча должен быть положительным")
    if len({path.resolve() for path in args.models}) != len(args.models):
        parser.error("Укажите каждую модель один раз")
    if args.scores and args.scores.resolve() == args.output.resolve():
        parser.error("Для оценок и ответов нужны разные файлы")
    for path in (args.output, args.scores):
        if path and path.exists():
            parser.error(f"Файл {path} уже существует. Выберите новое имя")

    dialogs = pd.read_csv(args.test_csv, dtype="string", keep_default_na=False)
    if not dialogs["chat_id"].is_unique or dialogs["chat_id"].str.strip().eq("").any():
        parser.error("Нужны уникальные непустые chat_id")
    items = candidate_rows(dialogs, pattern=currency_pattern_v8)
    if "vertical" in dialogs:
        items["vertical"] = items["dialog"].map(dialogs["vertical"])
    modes = {json.loads((folder / "config.json").read_text(encoding="utf-8")).get("extended", False)
             for folder in args.models}
    if len(modes) != 1:
        parser.error("Для ансамбля выберите модели с одинаковым типом контекста")
    items["input"] = candidate_texts(dialogs, items, extended=modes.pop())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = ensemble_scores(items, args.models, args.batch_size, device, args.allow_smoke)
    answers = dialogs[["chat_id"]].copy()
    if isinstance(scores, pd.DataFrame):
        if args.recover_scale:
            parser.error("R2 выбирает ответ по вероятности. Уберите --recover-scale")
        answers["target_price"] = ranking.answers(dialogs, items, scores)
    else:
        answers["target_price"] = price_answers(dialogs, items, scores, recover_scale=args.recover_scale)
        scores = scores.to_frame("score")

    if args.scores:
        details = pd.DataFrame({
            "chat_id": items["dialog"].map(dialogs["chat_id"]),
            "message_index": items["message_index"],
        }).join(scores)
        args.scores.parent.mkdir(parents=True, exist_ok=True)
        details.to_csv(args.scores, index_label="candidate_id", mode="x")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    answers.to_csv(args.output, index=False, mode="x")
    print(f"Записано {len(answers)} строк в {args.output}")


if __name__ == "__main__":
    main()
