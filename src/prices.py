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
    "мл": 1_000_000, "мил": 1_000_000, "мил.": 1_000_000,
    "млн": 1_000_000, "млн.": 1_000_000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000,
    "лям": 1_000_000, "ляма": 1_000_000, "лямов": 1_000_000,
}


# В старых экспериментах «мл» ещё не обозначало миллион.
units_v4_to_v7 = tuple(unit for unit in multipliers if unit != "мл")


def build_scale_pattern(currency_pattern=None, *, units=units_v4_to_v7, omit_final_dot=False):
    """Собираем варианты разрядности из ключей multipliers."""
    ending = r"\b" if currency_pattern is None else rf"(?=\b|{currency_pattern})"
    parts = []
    # Сначала проверяем длинные варианты, например «тыс.» перед «тыс».
    for unit in sorted(units, key=len, reverse=True):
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


def currency_units(dot):
    """Точка возможна только у сокращений «р» и «руб»."""
    return (
        rf"{currency_sign}"
        rf"|(?:руб|р)\b{dot}"
        r"|(?:рубль|рубля|рублей|рубли|рублях|доллар(?:а|ов)?|евро|RUB|USD|EUR)\b"
    )


def price_pattern(number_pattern, scale, currency):
    return re.compile(
        rf"(?:(?P<prefix>{currency_sign}){gap})?"
        rf"(?P<number>{number_pattern})"
        rf"(?:{gap}(?P<scale>{scale}))?"
        rf"(?:{gap}(?P<currency>{currency}))?",
        re.IGNORECASE,
    )


def compile_currency_pattern(number_pattern, *, omit_final_dot=False):
    # В v7 точка сокращения сохраняется, если за ней есть символ в реплике.
    dot = r"(?:\.(?!\Z))?" if omit_final_dot else r"\.?"
    currency = currency_units(dot)
    scale = build_scale_pattern(currency, omit_final_dot=omit_final_dot)
    return price_pattern(number_pattern, scale, currency)


# В v5 и v6 один шаблон, различается только способ сравнения сумм.
currency_pattern = compile_currency_pattern(decimal_pattern.pattern)


def build_grouped_number_pattern(integer):
    # Проверяем группы тысяч до дробей. После групп тысяч дробь отделяет другой знак.
    return (
        rf"(?P<dot_groups>(?:{integer})(?:\.\d{{3}})+(?!\d)(?:,\d+)?)"
        rf"|(?P<comma_groups>(?:{integer})(?:,\d{{3}})+(?!\d)(?:\.\d+)?)"
        rf"|(?:{integer})(?:[.,]\d+)?"
    )


grouped_number_pattern = build_grouped_number_pattern(integer_pattern)

currency_pattern_v7 = compile_currency_pattern(grouped_number_pattern, omit_final_dot=True)


def compile_v8_pattern(number_pattern, *, units=multipliers):
    """Сохраняем обе точки в «т.р.», но не одиночную в конце «тыс.» или «руб.»."""
    currency = currency_units(dot="")
    plain_units = [unit for unit in units if not unit.endswith(".")]
    plain_scale = build_scale_pattern(currency, units=plain_units)

    # В «тыс. руб.» точку после разрядности берём только перед валютой.
    dotted_units = [re.escape(unit) for unit in units if unit.endswith(".")]
    dotted_scale = rf"(?P<dotted>{'|'.join(dotted_units)})(?={gap}(?:{currency}))"
    scale = rf"{dotted_scale}|{plain_scale}"

    # Условие (?(dotted)...) разрешает точку после «р» или «руб»,
    # только если ранее совпало сокращение с точкой из группы dotted.
    currency = currency_units(dot=r"(?(dotted)\.?)")
    return price_pattern(number_pattern, scale, currency)


# Например, «1250 000» и «15  000». Между группами не переходим на новую строку.
integer_pattern_v8 = r"\d{1,4}(?:[ \t\u00a0\u202f]+\d{3})+(?!\d)|\d+"
spaced_number_pattern_v8 = build_grouped_number_pattern(integer_pattern_v8)

# Сначала пробуем группы тысяч (1’850, 1'200'000), затем дробь (1'5).
grouped_number_pattern_v8 = (
    r"(?P<apostrophe_groups>\d+(?:['’]\d{3})+(?!\d)(?:[.,]\d+)?)"
    r"|(?P<apostrophe_decimal>\d+['’]\d+)"
    rf"|{spaced_number_pattern_v8}"
)
currency_pattern_v8 = compile_v8_pattern(grouped_number_pattern_v8)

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


def extract_candidates(payload, pattern=DEFAULT_PATTERN, *, seller=False):
    """По умолчанию ищем суммы покупателя. Для контекста можно выбрать продавца."""
    candidates = []
    for index, message in enumerate(json.loads(payload)):
        if bool(message["side"]) != seller:
            continue
        for match in pattern.finditer(message["text"]):
            groups = match.groupdict()
            number_text = groups.get("number", match.group(0))
            if groups.get("dot_groups"):
                number_text = number_text.replace(".", "")
            elif groups.get("comma_groups"):
                number_text = number_text.replace(",", "")
            elif groups.get("apostrophe_groups"):
                number_text = re.sub(r"['’]", "", number_text)
            elif groups.get("apostrophe_decimal"):
                number_text = re.sub(r"['’]", ".", number_text)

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


def predict_v8(payload):
    """Выбираем максимум с правилами v8 для точек, пробелов, апострофов и «мл»."""
    return predict_price(payload, currency_pattern_v8)
