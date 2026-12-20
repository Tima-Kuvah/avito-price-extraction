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

# Сначала проверяем длинные варианты, например «тыс.» перед «тыс».
units = sorted(multipliers, key=len, reverse=True)
scale_parts = []
for unit in units:
    part = re.escape(unit)
    if not unit.endswith("."):
        part += r"\b"
    scale_parts.append(part)

scale_suffix = "|".join(scale_parts)

price_with_scale = re.compile(
    rf"(?P<number>{decimal_pattern.pattern})(?:[ \t\u00a0\u202f]*(?:{scale_suffix}))?",
    re.IGNORECASE,
)

gap = r"[ \t\u00a0\u202f]*"
currency_sign = r"[₽$€]"
currency = (
    rf"{currency_sign}"
    r"|(?:руб|р)\b\.?"
    r"|(?:рубль|рубля|рублей|рубли|рублях|доллар(?:а|ов)?|евро|RUB|USD|EUR)\b"
)

# Слитно с валютой пишутся однобуквенные обозначения и сокращения,
# для которых в словаре есть вариант с точкой («тр», «тысруб»).
short_units = [unit for unit in units if len(unit) == 1 or unit + "." in multipliers]
short_pattern = "|".join(re.escape(unit) for unit in short_units)
joined_scale = rf"(?:{short_pattern})(?={currency})"
scale = rf"(?:{scale_suffix}|{joined_scale})"

currency_pattern = re.compile(
    rf"(?:(?P<prefix>{currency_sign}){gap})?"
    rf"(?P<number>{decimal_pattern.pattern})"
    rf"(?:{gap}(?P<scale>{scale}))?"
    rf"(?:{gap}(?P<currency>{currency}))?",
    re.IGNORECASE,
)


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


def extract_candidates(payload, pattern=currency_pattern):
    """Оставляем каждое вхождение. end указывает на символ после суммы."""
    candidates = []
    for index, message in enumerate(json.loads(payload)):
        if message["side"]:
            continue
        for match in pattern.finditer(message["text"]):
            groups = match.groupdict()
            candidates.append(Candidate(
                text=match.group(0),
                message_index=index,
                start=match.start(),
                end=match.end(),
                number=decimal_value(groups.get("number", match.group(0))),
                scale=groups.get("scale") or "",
                currency=groups.get("currency") or groups.get("prefix") or "",
            ))
    return candidates


def predict_price(payload, pattern=currency_pattern, *, use_scale=True):
    """При равенстве сохраняем первое вхождение по порядку диалога."""
    candidates = extract_candidates(payload, pattern)
    if not candidates:
        return "NONE"
    if use_scale:
        best = max(candidates, key=lambda item: item.value)
    else:
        best = max(candidates, key=lambda item: item.number)
    return best.text
