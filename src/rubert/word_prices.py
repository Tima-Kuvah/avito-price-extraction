"""Дополнительные кандидаты, записанные словами. Исходная пунктуация и регистр сохраняются."""

import json
import re

import pandas as pd

import torch

from ..ml import mask_context
from ..prices import currency_pattern_v8
from .data import candidate_texts
from .predict import ensemble_scores
from .r3 import answers


SMALL = (
    r"один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|"
    r"семнадцать|восемнадцать|девятнадцать|полтора|полторы"
)
TENS = r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто"
HUNDREDS = r"сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот"
LOW = rf"(?:(?:{TENS})(?:\s+(?:{SMALL}))?|{SMALL})"
NUMBER = rf"(?:(?:{HUNDREDS})(?:\s+{LOW})?|{LOW})"
MILLION = r"миллион(?:а|ов)?|мильон|лям(?:а|ов)?|лимон(?:а|ов)?|лямон|полмиллиона"
THOUSAND = r"тысяч(?:а|у|и)?|тыщ(?:а|у|и)?|тыс|косарь|косаря|косарей"
SLANG = r"сотку|сотка|полтинник|десятку|пятихатку|пятихатка|штуку|штуки|штук"
CURRENCY = r"руб(?:ль|ля|лей|ли)?|рубл[её]в|р|доллар(?:а|ов)?|евро|₽"
WORDS = re.compile(
    rf"(?<!\w)(?:(?:{NUMBER}\s+)?(?P<scale>{MILLION}|{THOUSAND})"
    rf"(?:\s+{NUMBER}(?:\s+(?:{THOUSAND}))?)?|(?P<slang>{SLANG})|(?P<number>{NUMBER}))"
    rf"(?:\s*(?P<currency>{CURRENCY}))?(?!\w)", re.I,
)
OFFER = re.compile(
    r"(?:\bза|\bдо|\bдам|готов|предложу|предлагаю|заберу|бюджет|максимум|потолок|рассчитыва[а-я]*)[ :\-]*$",
    re.I,
)
SUFFIX = re.compile(r"^[ ,]*(?:заберу|забрать|дам|устроит|отдадите|предлагаю|договоримся|готов|край|максимум)\b", re.I)


def word_candidates(dialogs):
    rows = []
    for dialog in dialogs.itertuples():
        for j, msg in enumerate(json.loads(dialog.payload)):
            if msg["side"]:
                continue
            text = msg["text"]
            seen = list(currency_pattern_v8.finditer(text))
            for m in WORDS.finditer(text):
                if any(c.start() < m.end() and c.end() > m.start() for c in seen):
                    continue
                left, right = text[:m.start()], text[m.end():]
                cue = bool(OFFER.search(left) or SUFFIX.search(right))
                explicit = bool(m["scale"] or m["currency"])
                if not (explicit and cue):
                    continue
                marker = "[CAND]"
                for unit in (m["scale"], m["currency"]):
                    if unit:
                        marker += " " + unit
                masked = (mask_context(left, pattern=currency_pattern_v8) + marker
                          + mask_context(right, pattern=currency_pattern_v8))
                rows.append((dialog.Index, j, m[0], masked))
    return pd.DataFrame(rows, columns=["dialog", "message_index", "text", "context"])


def recover_words(dialogs, predictions, runs):
    """Только для NONE проверяем словесные цены теми же пятью моделями R1."""
    candidates = word_candidates(dialogs.loc[predictions.eq("NONE")])
    if candidates.empty:
        return predictions.copy()
    candidates["input"] = candidate_texts(dialogs, candidates)
    folders = [runs / f"fold-{k}" / "best" for k in range(5)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = ensemble_scores(candidates, folders, 16, device)
    extra = answers(dialogs, candidates, scores, 0.5)
    return predictions.where(predictions.ne("NONE"), extra)
