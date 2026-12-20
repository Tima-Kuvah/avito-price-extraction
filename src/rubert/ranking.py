"""R2. Сравнение точных фрагментов в пределах одного диалога."""

from dataclasses import dataclass

import pandas as pd
import torch
from torch.utils.checkpoint import checkpoint

from ..metrics import avito_scores
from ..ml import build_candidates, load_train
from ..prices import currency_pattern_v8
from .data import candidate_texts, encode_examples


@dataclass
class Group:
    positions: list[int]  # Позиции строк в таблице кандидатов.
    options: list[int]    # Номер ответа для каждого вхождения. 0 зарезервирован для NONE.
    target: int | None    # None означает отсутствие эталона среди вариантов.


def groups(items, dialogs=None):
    """Каждый уникальный текст получает один номер, даже если упоминался несколько раз."""
    texts = items["text"].tolist()
    result = []
    for dialog, positions in items.groupby("dialog", sort=False).indices.items():
        numbers = {"NONE": 0}
        options = [numbers.setdefault(texts[i], len(numbers)) for i in positions]
        target = None if dialogs is None else numbers.get(dialogs.at[dialog, "target"])
        result.append(Group(positions.tolist(), options, target))
    return result


def option_logits(logits, options):
    # Разность двух выходов BERT задаёт оценку относительно NONE с оценкой 0.
    margins = logits[:, 1].float() - logits[:, 0].float()
    # Одинаковые строки конкурируют за один ответ. Повторы не дают бонус за частоту.
    initial = margins.new_full((max(options) + 1,), -torch.inf)
    initial[0] = 0
    return initial.scatter_reduce(0, margins.new_tensor(options, dtype=torch.long),
                                  margins, reduce="amax")


def prepare(args, tokenizer):
    if args.prepared:
        from .bundle import read_all
        examples, dialogs, items = read_all(args.prepared, args.max_length)
    else:
        dialogs, folds = load_train(args.data_dir)
        items = build_candidates(dialogs, folds, pattern=currency_pattern_v8)
        dialogs = dialogs.assign(fold=folds)
        texts = candidate_texts(dialogs, items)
        inputs = texts.to_frame("input").assign(vertical=items["vertical"])
        examples = encode_examples(inputs, tokenizer, args.max_length, args.services_head)

    held_out = dialogs["fold"].eq(args.fold) if args.fold is not None else pd.Series(False, index=dialogs.index)
    check = dialogs.loc[held_out]
    mask = items["dialog"].isin(check.index)
    training = []
    skipped = 0
    for group in groups(items, dialogs):
        if mask.iloc[group.positions[0]]:
            continue
        if group.target is None:
            skipped += 1
            continue
        training.append(([examples[i] for i in group.positions], group.options, group.target))
    print("Пропущено при обучении диалогов с кандидатами без эталона", skipped)
    check_examples = [example for example, keep in zip(examples, mask) if keep]
    return training, check_examples, check, items.loc[mask]


def training_loss(model, batch, collate, device, chunk_size):
    """Батч состоит из диалогов. Каждый диалог даёт один член функции потерь."""
    examples = [row for rows, _, _ in batch for row in rows]

    def forward(inputs):
        return model(**inputs).logits

    # Даже длинный диалог сравниваем целиком. При нехватке места для всех
    # вхождений пересчитываем активации частей при обратном проходе.
    outputs = []
    for start in range(0, len(examples), chunk_size):
        inputs = collate(examples[start:start + chunk_size]).to(device)
        if len(examples) > chunk_size:
            logits = checkpoint(forward, inputs, use_reentrant=False)
        else:
            logits = forward(inputs)
        outputs.append(logits)

    logits = torch.cat(outputs)
    losses = []
    offset = 0
    for rows, options, target in batch:
        end = offset + len(rows)
        values = option_logits(logits[offset:end], options)
        losses.append(-values.log_softmax(dim=0)[target])
        offset = end
    return torch.stack(losses).mean()


def rank_scores(logits, items, dialogs=None):
    """Одна вероятность на вариант ответа. У повторов одной строки она общая."""
    if len(logits) != len(items):
        raise ValueError("Ожидалась оценка каждого вхождения")
    output = torch.empty((len(items), 2), dtype=torch.float64)
    losses = []
    for group in groups(items, dialogs):
        values = option_logits(logits[group.positions], group.options)
        log_p = values.log_softmax(dim=0)
        if group.target is not None:
            losses.append(-log_p[group.target].item())
        p = log_p.double().exp()
        output[group.positions, 0] = p[group.options]
        output[group.positions, 1] = p[0]
    if not torch.isfinite(output).all():
        raise ValueError("Некорректные вероятности R2")
    scores = pd.DataFrame(output.numpy(), index=items.index, columns=["score", "p_none"])
    return scores, sum(losses) / len(losses) if losses else None


def answers(dialogs, items, scores):
    if not scores.index.equals(items.index):
        raise ValueError("Порядок оценок не совпадает с порядком кандидатов")
    # При равенстве с NONE воздерживаемся. Для остальных ничьих берём первое вхождение.
    winners = items.loc[scores["score"] > scores["p_none"]].copy()
    winners["probability"] = scores["score"]
    first = winners.sort_values("probability", ascending=False, kind="stable").drop_duplicates("dialog")
    return first.set_index("dialog")["text"].reindex(dialogs.index, fill_value="NONE")


def evaluate(dialogs, items, scores):
    f1 = avito_scores(dialogs, answers(dialogs, items, scores))["F1"]
    return {"R2": {**f1.to_dict(), "Macro-F1": float(f1.mean())}}
