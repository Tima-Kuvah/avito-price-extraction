"""Кандидаты из реплик покупателя. Индексы и границы отсчитываются от нуля."""

import json
import re
from dataclasses import dataclass
from decimal import Decimal


money_with_spaces = re.compile(r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+")


def numeric_value(text):
    # Пробелы удаляем только при сравнении. В ответе сохраняем исходный текст.
    return int("".join(text.split()))


integer_pattern = money_with_spaces.pattern
decimal_pattern = re.compile(rf"(?:{integer_pattern})(?:[.,]\d+)?")


def decimal_value(text):
    normalized = "".join(text.split()).replace(",", ".")
    return Decimal(normalized)


multipliers = {
    # Тысячи
    "к": 1_000, "k": 1_000, "кес": 1_000,
    "т": 1_000, "т.": 1_000, "тыс": 1_000, "тыс.": 1_000,
    "тысяч": 1_000, "тысяча": 1_000, "тысячи": 1_000, "тысячу": 1_000,
    "тыщ": 1_000, "тыща": 1_000, "тыщи": 1_000, "тыщу": 1_000,
    # Миллионы
    "кк": 1_000_000, "kk": 1_000_000, "кk": 1_000_000, "kк": 1_000_000,
    "мил": 1_000_000, "мил.": 1_000_000, "млн": 1_000_000, "млн.": 1_000_000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000,
    "лям": 1_000_000, "ляма": 1_000_000, "лямов": 1_000_000,
}


def build_scale_pattern(currency_pattern=None, *, omit_final_dot=False):
    """Собираем варианты разрядности из ключей multipliers."""
    ending = r"\b" if currency_pattern is None else rf"(?=\b|{currency_pattern})"
    parts = []
    # Сначала проверяем длинные варианты, например «тыс.» перед «тыс».
    for unit in sorted(multipliers, key=len, reverse=True):
        part = re.escape(unit)
        if unit.endswith("."):
            if omit_final_dot:
                part += r"(?!\Z)"
        else:
            part += ending
        parts.append(part)
    return "|".join(parts)


gap = r"[ \t\u00a0\u202f]*"
currency_sign = r"[₽$€]"

price_with_scale = re.compile(
    rf"(?P<number>{decimal_pattern.pattern})(?:{gap}(?:{build_scale_pattern()}))?",
    re.IGNORECASE,
)


def compile_currency_pattern(number_pattern, *, omit_final_dot=False):
    # В v7 точка сокращения сохраняется, если за ней есть символ в реплике.
    dot = r"(?:\.(?!\Z))?" if omit_final_dot else r"\.?"
    currency = (
        rf"{currency_sign}"
        rf"|(?:руб|р)\b{dot}"
        r"|(?:рубль|рубля|рублей|рубли|рублях|доллар(?:а|ов)?|евро|RUB|USD|EUR)\b"
    )
    scale = build_scale_pattern(currency, omit_final_dot=omit_final_dot)
    return re.compile(
        rf"(?:(?P<prefix>{currency_sign}){gap})?"
        rf"(?P<number>{number_pattern})"
        rf"(?:{gap}(?P<scale>{scale}))?"
        rf"(?:{gap}(?P<currency>{currency}))?",
        re.IGNORECASE,
    )


# В v5 и v6 один шаблон, различается только способ сравнения сумм.
currency_pattern = compile_currency_pattern(decimal_pattern.pattern)

# Проверяем группы тысяч до дробей. За каждой группой ровно три цифры.
# Если дробная часть идёт после групп тысяч, её отделяет другой знак.
grouped_number_pattern = (
    rf"(?P<dot_groups>(?:{integer_pattern})(?:\.\d{{3}})+(?!\d)(?:,\d+)?)"
    rf"|(?P<comma_groups>(?:{integer_pattern})(?:,\d{{3}})+(?!\d)(?:\.\d+)?)"
    rf"|{decimal_pattern.pattern}"
)
currency_pattern_v7 = compile_currency_pattern(grouped_number_pattern, omit_final_dot=True)
DEFAULT_PATTERN = currency_pattern_v7


@dataclass(frozen=True)
class Candidate:
    text: str
    message_index: int
    start: int
    end: int
    number: Decimal
    scale: str
    currency: str

    @property
    def value(self):
        """Сумма с учётом только явно указанного множителя."""
        return self.number * multipliers.get(self.scale.lower(), 1)


def extract_candidates(payload, pattern=DEFAULT_PATTERN):
    """Оставляем каждое вхождение. end указывает на символ после суммы."""
    candidates = []
    for index, message in enumerate(json.loads(payload)):
        if message["side"]:
            continue
        for match in pattern.finditer(message["text"]):
            groups = match.groupdict()
            number_text = groups.get("number", match.group(0))
            if groups.get("dot_groups"):
                number_text = number_text.replace(".", "")
            elif groups.get("comma_groups"):
                number_text = number_text.replace(",", "")

            candidates.append(Candidate(
                text=match.group(0),
                message_index=index,
                start=match.start(),
                end=match.end(),
                number=decimal_value(number_text),
                scale=groups.get("scale") or "",
                currency=groups.get("currency") or groups.get("prefix") or "",
            ))
    return candidates


def predict_price(payload, pattern=DEFAULT_PATTERN, *, use_scale=True):
    """При равенстве сохраняем первое вхождение по порядку диалога."""
    candidates = extract_candidates(payload, pattern)
    if not candidates:
        return "NONE"
    if use_scale:
        best = max(candidates, key=lambda item: item.value)
    else:
        best = max(candidates, key=lambda item: item.number)
    return best.text


def predict_v6(payload):
    """Сравниваем суммы с учётом разрядности по правилам v6."""
    return predict_price(payload, currency_pattern)


def predict_v7(payload):
    """Выбираем максимум с разделителями тысяч и правилом конечной точки."""
    return predict_price(payload, currency_pattern_v7)
