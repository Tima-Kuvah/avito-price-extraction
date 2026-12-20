"""Входы R1.1. Один пример соответствует одному вхождению кандидата."""

import json
import math

import pandas as pd
from transformers import AutoTokenizer

from ..metrics import VERTICALS
from ..ml import build_candidates, collect_neighbors, load_train, mask_context
from ..prices import currency_pattern_v8

MODEL_NAME = "DeepPavlov/rubert-base-cased-conversational"
REVISION = "645946ce91842a52eaacb2705c77e59194145ffa"
MARKERS = ["[CAND]", "[NUM]", "[BUYER]", "[SELLER]"]


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION, do_lower_case=False)
    tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
    return tokenizer


def format_context(row):
    messages = []
    if row.prev_seller.strip():
        messages.append("[SELLER] " + row.prev_seller)
    messages.append("[BUYER] " + row.buyer)
    if row.next_seller.strip():
        messages.append("[SELLER] " + row.next_seller)
    return " ".join(messages)


def extended_texts(dialogs, items):
    """По одной ближайшей реплике каждого автора до и после кандидата."""
    texts = {}
    for dialog, group in items.groupby("dialog", sort=False):
        messages = json.loads(dialogs.at[dialog, "payload"])
        for index, rows in group.groupby("message_index", sort=False):
            neighbors = {}
            for step in (-1, 1):
                seen = set()
                stop = -1 if step < 0 else len(messages)
                for pos in range(index + step, stop, step):
                    message = messages[pos]
                    side = message["side"]
                    if side in seen or not message["text"].strip():
                        continue
                    seen.add(side)
                    role = "[SELLER]" if side else "[BUYER]"
                    neighbors[pos] = role + " " + mask_context(message["text"], pattern=currency_pattern_v8)
                    if len(seen) == 2:
                        break
            for row in rows.itertuples():
                neighbors[index] = "[BUYER] " + row.context
                texts[row.Index] = " ".join(neighbors[pos] for pos in sorted(neighbors))
    return pd.Series(texts, index=items.index, dtype="string")


def candidate_texts(dialogs, items, extended=False):
    """Один и тот же порядок реплик для обучения, проверки и test."""
    if items.empty:
        return pd.Series(index=items.index, dtype="string")
    if extended:
        return extended_texts(dialogs, items)
    neighbors = collect_neighbors(dialogs, items, pattern=currency_pattern_v8)
    parts = neighbors[["prev_seller", "next_seller"]].assign(buyer=items["context"])
    return pd.Series([format_context(row) for row in parts.itertuples()], index=items.index)


def prepare_fold(data_dir, fold, extended=False):
    """При fold=None все размеченные примеры схемы B идут в обучение."""
    dialogs, folds = load_train(data_dir)
    items = build_candidates(dialogs, folds, pattern=currency_pattern_v8)
    texts = candidate_texts(dialogs, items, extended)

    # В проверочной части сохраняем и неоднозначных кандидатов, и диалоги без чисел.
    held_out = folds.eq(fold) if fold is not None else pd.Series(False, index=dialogs.index)
    check = items["dialog"].isin(dialogs.index[held_out])
    learn = ~check & items["B"].notna()
    training = pd.DataFrame({"input": texts[learn], "label": items.loc[learn, "B"].astype(int),
                             "vertical": items.loc[learn, "vertical"], "value": items.loc[learn, "value"]})
    candidates = items.loc[check, ["dialog", "message_index", "text", "scale", "value", "vertical"]].copy()
    candidates["input"] = texts[check]
    return training, dialogs.loc[held_out], candidates


def crop_around_candidate(ids, cand_id, budget):
    """На входе токены без [CLS] и [SEP]. Сдвигаем окно к краю, если нужно."""
    if budget < 1 or ids.count(cand_id) != 1:
        raise ValueError("Нужен ровно один [CAND] и место для него")
    if len(ids) <= budget:
        return ids
    center = ids.index(cand_id)
    start = min(max(0, center - budget // 2), len(ids) - budget)
    return ids[start:start + budget]


def encode_examples(frame, tokenizer, max_length, services_head=False, extended=False):
    if services_head and ("vertical" not in frame or not frame["vertical"].isin(VERTICALS).all()):
        raise ValueError("Для выбора головы нужна известная категория каждого кандидата")
    cand_id = tokenizer.convert_tokens_to_ids("[CAND]")
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    examples = []
    for start in range(0, len(frame), 256):
        batch = frame.iloc[start:start + 256]
        tokens = tokenizer(batch["input"].tolist(), add_special_tokens=False, verbose=False)
        for row, ids in zip(batch.itertuples(), tokens["input_ids"]):
            window = crop_around_candidate(ids, cand_id, budget)
            example = {"input_ids": tokenizer.build_inputs_with_special_tokens(window)}
            if services_head:
                example["is_service"] = int(row.vertical == "Services")
            if extended:
                # Сумму передаём отдельным признаком. Ноль также имеет конечное значение.
                example["log_amount"] = math.log10(1 + row.value)
            if "label" in frame:
                example["labels"] = row.label
            examples.append(example)
    return examples
