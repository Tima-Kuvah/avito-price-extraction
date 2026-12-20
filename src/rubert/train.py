"""Обучение R1.1 или R2 с проверкой на фолде либо на всём очищенном train."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer, BertConfig, BertForSequenceClassification, DataCollatorWithPadding,
    get_linear_schedule_with_warmup, set_seed,
)

from ..metrics import avito_scores
from ..ml import price_answers
from . import ranking
from .heads import BertWithServicesHead
from .data import MODEL_NAME, REVISION, encode_examples, load_tokenizer, prepare_fold


def build_model(tokenizer, smoke, services_head=False, extended=False):
    model_class = BertWithServicesHead if services_head else BertForSequenceClassification
    options = {"extended": True} if extended else {}
    if smoke:
        # Маленькая случайная модель проверяет код без скачивания весов RuBERT.
        config = BertConfig(
            vocab_size=tokenizer.vocab_size, hidden_size=24, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=48,
        )
        model = model_class(config, **options)
    else:
        model = model_class.from_pretrained(
            MODEL_NAME, revision=REVISION, num_labels=2, **options,
        )

    # В исходной модели могут быть лишние строки после конца словаря.
    # Сначала оставляем исходный словарь, затем инициализируем новые маркеры.
    model.resize_token_embeddings(tokenizer.vocab_size, mean_resizing=False)
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    if services_head:
        # Обе головы стартуют с одинаковых значений, но имеют независимые параметры.
        model.services_classifier.load_state_dict(model.classifier.state_dict())
    return model


@torch.inference_mode()
def predict_logits(model, loader, device):
    model.eval()
    batches = []
    for batch in loader:
        logits = model(**batch.to(device)).logits
        batches.append(logits.cpu())
    return torch.cat(batches) if batches else torch.empty((0, 2))


def probabilities(logits, index):
    scores = pd.Series(logits.softmax(dim=1)[:, 1].tolist(), index=index, dtype=float)
    if not scores.between(0, 1).all():
        raise ValueError("Получены некорректные оценки")
    return scores


def predict_scores(model, loader, index, device):
    return probabilities(predict_logits(model, loader, device), index)


def validation_loss(logits, dialogs, items):
    """Та же схема B, что в train. Неоднозначные примеры не имеют метки."""
    targets = items["dialog"].map(dialogs["target"])
    positive = items["text"].eq(targets)
    labeled = positive | targets.eq("NONE")
    labels = torch.tensor(positive[labeled].astype(int).tolist(), dtype=torch.long)
    mask = torch.tensor(labeled.tolist(), dtype=torch.bool)
    return torch.nn.functional.cross_entropy(logits[mask], labels).item()


def evaluate(dialogs, items, scores):
    results = {}
    for version, recover in [("R1", False), ("R1+B6", True)]:
        answers = price_answers(dialogs, items, scores, recover_scale=recover)
        f1 = avito_scores(dialogs, answers)["F1"]
        results[version] = {**f1.to_dict(), "Macro-F1": float(f1.mean())}
    return results


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def should_stop(history, primary, patience):
    """Равенство с лучшим результатом не сбрасывает счётчик."""
    if not patience or len(history) <= patience:
        return False
    best = max(history, key=lambda row: row[primary]["Macro-F1"])
    return history[-1]["epoch"] - best["epoch"] >= patience


def run(args):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство", device, flush=True)
    if args.prepared:
        tokenizer = AutoTokenizer.from_pretrained(
            args.prepared / "tokenizer", local_files_only=True, fix_mistral_regex=False,
        )
    else:
        tokenizer = load_tokenizer()
    if args.ranking:
        train_examples, check_examples, dialogs, items = ranking.prepare(args, tokenizer)
        print("R2. Кандидатов для обучения", sum(len(rows) for rows, _, _ in train_examples))
    elif args.prepared:
        from .bundle import read_examples
        train_examples, check_examples, dialogs, items = read_examples(
            args.prepared, args.fold, args.max_length
        )
    else:
        train, dialogs, items = prepare_fold(args.data_dir, args.fold, args.extended)
        train_examples = encode_examples(train, tokenizer, args.max_length, args.services_head, args.extended)
        check_examples = encode_examples(items, tokenizer, args.max_length, args.services_head, args.extended)
    first = train_examples[0][0][0] if args.ranking else train_examples[0]
    if ("log_amount" in first) != args.extended:
        raise ValueError("Проверьте соответствие пакета параметру --extended")
    if ("is_service" in first) != args.services_head:
        raise ValueError("Проверьте соответствие пакета параметру --services-head")
    if args.smoke:
        import random
        train_examples = random.Random(42).sample(train_examples, min(len(train_examples), 32))
    print("Диалогов для R2" if args.ranking else "Обучающих примеров", len(train_examples),
          "Проверочных кандидатов", len(items), flush=True)

    collate = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(
        train_examples,
        batch_size=args.batch_size, shuffle=True, collate_fn=list if args.ranking else collate,
    )
    # Сохраняем исходный порядок кандидатов для привязки оценок.
    check_loader = DataLoader(
        check_examples,
        batch_size=args.batch_size, shuffle=False, collate_fn=collate,
    )
    epochs = 1 if args.smoke and not args.checkpoint else args.epochs
    steps = len(train_loader) * epochs
    if args.benchmark_steps > steps:
        raise ValueError("Число шагов замера превышает длину обучения")
    model = build_model(tokenizer, args.smoke, args.services_head, args.extended).to(device)
    # Эти параметры сохраняются вместе с весами даже при переносе одной папки.
    model.config.r1_max_length = args.max_length
    model.config.r1_smoke = args.smoke
    model.config.rubert_task = "R2" if args.ranking else "R1"
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    # На CPU используем float32. На GPU предпочитаем bfloat16, если он доступен.
    use_cuda = device.type == "cuda"
    dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and dtype == torch.float16)

    args.output.mkdir(parents=True, exist_ok=args.checkpoint)
    config = {
        **vars(args), "data_dir": str(args.data_dir), "output": str(args.output),
        "prepared": str(args.prepared) if args.prepared else None,
        "epochs": epochs, "model": "tiny-random" if args.smoke else MODEL_NAME,
        "revision": REVISION, "seed": 42, "threshold": None if args.ranking else 0.5,
        "device": str(device), "precision": str(dtype if use_cuda else torch.float32),
    }
    config_file = args.output / "config.json"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != config:
        raise ValueError("Параметры запуска отличаются от сохранённых")
    if not config_file.exists():
        save_json(config_file, config)
    best = -1
    history = []
    step = 0
    elapsed = 0
    checkpoint = args.output / "resume.pt"
    if args.checkpoint and checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best, step = state["history"], state["best"], state["step"]
        torch.set_rng_state(state["rng"])
        if use_cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        print("Продолжаем с эпохи", len(history) + 1, flush=True)
    for epoch in range(len(history) + 1, epochs + 1):
        model.train()
        start = perf_counter()
        loss_sum = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=use_cuda):
                if args.ranking:
                    loss = ranking.training_loss(model, batch, collate, device, args.batch_size)
                else:
                    loss = model(**batch.to(device)).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            step += 1
            loss_sum += loss.detach() * (len(batch) if args.ranking else len(batch["labels"]))
            if step % 100 == 0:
                print(f"Шаг {step}/{steps}, loss = {loss.item():.4f}", flush=True)

            if step == args.benchmark_steps or (step == 100 and not args.benchmark_steps):
                if use_cuda:
                    torch.cuda.synchronize()
                seconds = elapsed + perf_counter() - start
                stats = {
                    "steps": step, "seconds": seconds,
                    "estimated_train_minutes": seconds * steps / step / 60,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if use_cuda else None,
                }
                save_json(args.output / "benchmark.json", stats)
                print(stats, flush=True)
                if args.benchmark_steps:
                    return

        train_loss = loss_sum.item() / len(train_examples)
        elapsed += perf_counter() - start
        if args.fold is None:
            history.append({"epoch": epoch, "train_loss": train_loss})
            save_json(args.output / "history.json", history)
            print(f"Эпоха {epoch}, loss = {train_loss:.4f}", flush=True)
            continue

        logits = predict_logits(model, check_loader, device)
        if args.ranking:
            scores, val_loss = ranking.rank_scores(logits, items, dialogs)
            metrics = ranking.evaluate(dialogs, items, scores)
        else:
            scores = probabilities(logits, items.index)
            val_loss = validation_loss(logits, dialogs, items)
            metrics = evaluate(dialogs, items, scores)
            scores = scores.to_frame("score")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **metrics})
        save_json(args.output / "history.json", history)

        # Индекс кандидата совпадает с индексом в ноутбуке 05 при тех же данных.
        predictions = pd.DataFrame({
            "chat_id": items["dialog"].map(dialogs["chat_id"]),
            "message_index": items["message_index"],
        }).join(scores)
        predictions.to_csv(args.output / f"scores_{epoch}.csv", index_label="candidate_id")
        primary = "R2" if args.ranking else "R1"
        quality = metrics[primary]["Macro-F1"]
        if not args.smoke:
            summary = ", ".join(f"{key}={value['Macro-F1']:.5f}" for key, value in metrics.items())
            print(f"Эпоха {epoch}/{epochs}, train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                  f"{summary}", flush=True)
        if quality > best:
            best = quality
            model.save_pretrained(args.output / "best")
            tokenizer.save_pretrained(args.output / "best")
            save_json(args.output / "best_epoch.json", {"epoch": epoch, primary: quality})

        if epoch < epochs and should_stop(history, primary, args.patience):
            save_json(args.output / "early_stop.json", {
                "epoch": epoch, "metric": primary, "best_macro_f1": best, "patience": args.patience,
            })
            print(f"Ранняя остановка после эпохи {epoch}/{epochs}. "
                  f"Лучший Macro-F1 {primary} = {best:.5f}", flush=True)
            break

        if args.checkpoint and epoch < epochs:
            # Записываем через временный файл, чтобы пережить обрыв во время записи.
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "history": history, "best": best, "step": step,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if use_cuda else None,
            }, temporary)
            temporary.replace(checkpoint)

    if args.fold is None:
        # Число эпох заранее выбираем на фолдах. Здесь нет отложенной части.
        model.save_pretrained(args.output / "final")
        tokenizer.save_pretrained(args.output / "final")
    if args.smoke:
        print("Проверка завершена. Случайные веса, метрики только для проверки кода.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--prepared", type=Path, help="Готовые примеры из пакета для GPU")
    parser.add_argument("--output", type=Path, required=True, help="Новая папка для результатов")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--fold", type=int, choices=range(5), default=0)
    split.add_argument("--full", dest="fold", action="store_const", const=None,
                       help="Все фолды для обучения, сохраняем последнюю эпоху")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, help="Сколько эпох ждать улучшения Macro-F1. 0 отключает остановку")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--checkpoint", action="store_true", help="Сохранять состояние между эпохами")
    parser.add_argument("--ranking", action="store_true", help="R2. Батч задаётся в диалогах")
    parser.add_argument("--services-head", action="store_true", help="Отдельная голова для Services")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Проверка на маленькой случайной модели")
    mode.add_argument("--benchmark-steps", type=int, default=0, help="Остановиться после замера скорости")
    parser.add_argument("--extended", action="store_true", help="R1-S с суммой и соседними репликами покупателя")
    args = parser.parse_args()
    if args.extended:
        if args.ranking:
            parser.error("--extended предназначен для R1-S")
        args.services_head = True
    if args.patience is None:
        args.patience = 2 if args.services_head and args.fold is not None and not args.benchmark_steps else 0
    if args.patience < 0 or (args.patience and (args.fold is None or args.benchmark_steps)):
        parser.error("Положительный --patience доступен только при проверке на фолде. Для отключения укажите 0")
    if args.checkpoint and (args.fold is None or args.benchmark_steps):
        parser.error("Сохранение состояния доступно только для обучения с проверкой на фолде")
    if args.output.exists() and not args.checkpoint:
        parser.error("Укажите новую папку, чтобы сохранить предыдущий запуск")
    if args.batch_size < 1 or args.epochs < 1 or args.lr <= 0 or args.benchmark_steps < 0:
        parser.error("Проверьте размер батча, число эпох, скорость обучения и число шагов")
    if not 3 <= args.max_length <= 512:
        parser.error("Длина входа должна быть от 3 до 512 токенов")
    run(args)


if __name__ == "__main__":
    main()
