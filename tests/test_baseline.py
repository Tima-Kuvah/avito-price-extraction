import json
import unittest
from decimal import Decimal

import pandas as pd

from src.metrics import avito_scores
from src.prices import (
    currency_pattern,
    currency_pattern_v7,
    extract_candidates,
    predict_price,
    predict_v6,
    predict_v7,
    price_with_scale,
)
from src.splits import dialogue_key, prepare_train


def chat(text):
    return json.dumps([{"side": False, "text": text}])


class BaselineTests(unittest.TestCase):
    def test_exact_fragment(self):
        self.assertEqual(predict_price(chat("500 или 12,5 К руб.?")), "12,5 К руб.")
        self.assertEqual(predict_price(chat("1.5 млн или 1700 тысяч")), "1700 тысяч")
        self.assertEqual(predict_price(chat("5к или 5 000")), "5к")

    def test_scale_followed_directly_by_currency(self):
        for text, unit, currency, value in [
            ("15тр", "т", "р", 15_000),
            ("15тысячрублей", "тысяч", "рублей", 15_000),
            ("2ккруб", "кк", "руб", 2_000_000),
            ("15 тыс. руб.", "тыс.", "руб.", 15_000),
        ]:
            with self.subTest(text=text):
                candidate, = extract_candidates(chat(text), currency_pattern)
                self.assertEqual(candidate.text, text)
                self.assertEqual(candidate.scale, unit)
                self.assertEqual(candidate.currency, currency)
                self.assertEqual(candidate.value, value)

        self.assertEqual(predict_price(chat("15тысячрублей"), price_with_scale), "15")
        self.assertEqual(predict_price(chat("500 км")), "500")
        self.assertEqual(predict_price(chat("15 тонн")), "15")

    def test_default_is_v7(self):
        payload = chat("125 тысяч или 150.000")
        self.assertEqual(extract_candidates(payload)[1].value, 150_000)
        self.assertEqual(predict_price(payload), "150.000")
        self.assertEqual(predict_price(payload), predict_v7(payload))
        self.assertEqual(predict_v6(payload), "125 тысяч")

        payload = chat("За 120 тыс.")
        self.assertEqual(extract_candidates(payload)[0].text, "120 тыс")
        self.assertEqual(predict_price(payload), "120 тыс")
        self.assertEqual(predict_v6(payload), "120 тыс.")

    def test_v7_punctuation_in_numbers(self):
        for text, value in [
            ("150.000", "150000"),
            ("150,000", "150000"),
            ("1.200.000 ₽", "1200000"),
            ("1,200,000 руб", "1200000"),
            ("1.200.000,50", "1200000.50"),
            ("1,200,000.50", "1200000.50"),
            ("1,25 млн", "1250000"),
            ("1.2005", "1.2005"),
        ]:
            with self.subTest(text=text):
                candidate, = extract_candidates(chat(text), currency_pattern_v7)
                self.assertEqual(candidate.text, text)
                self.assertEqual(candidate.value, Decimal(value))
        self.assertEqual(predict_v7(chat("125 тысяч или 150.000")), "150.000")

    def test_v7_omits_dot_only_at_end_of_message(self):
        for text, expected in [
            ("За 120 тыс.", "120 тыс"),
            ("За 120 тыс. заберу", "120 тыс."),
            ("За 120 тыс. руб.", "120 тыс. руб"),
            ("За 120 тыс. руб.?", "120 тыс. руб."),
            ("За 120 тыс. ", "120 тыс."),
            ("За 120 тыс.\n", "120 тыс."),
        ]:
            with self.subTest(text=text):
                candidate, = extract_candidates(chat(text), currency_pattern_v7)
                self.assertEqual(candidate.text, expected)
                self.assertEqual(text[candidate.start:candidate.end], expected)

    def test_ignore_seller_and_keep_positions(self):
        messages = [{"side": True, "text": "1000"}, {"side": False, "text": "500 и 500"}]
        items = extract_candidates(json.dumps(messages))
        self.assertEqual([(i.message_index, i.start, i.end) for i in items],
                         [(1, 0, 3), (1, 6, 9)])
        self.assertEqual(predict_price(json.dumps(messages[:1])), "NONE")

    def test_wrong_price_counts_twice(self):
        table = pd.DataFrame({"vertical": ["Goods"] * 3, "target": ["20", "12к", "NONE"]})
        scores = avito_scores(table, pd.Series(["20", "12000", "NONE"]), require_all=False)
        self.assertEqual(scores.loc["Goods", "F1"], 0.5)

    def test_missing_categories_and_undefined_f1(self):
        table = pd.DataFrame({"vertical": ["Goods"], "target": ["NONE"]})
        with self.assertRaises(ValueError):
            avito_scores(table, pd.Series(["10"]))
        with self.assertRaises(ValueError):
            avito_scores(table, pd.Series(["NONE"]), require_all=False)
        table["target"] = "10"
        scores = avito_scores(table, pd.Series(["NONE"]), require_all=False)
        self.assertEqual(scores.loc["Goods", "F1"], 0)

    def test_normalization_and_conflicts(self):
        train = pd.DataFrame({
            "payload": [chat(s) for s in ["За 10", "20", "20", "30", "30"]],
            "target": ["10", "NONE", "20", "30", "30"],
        })
        val = pd.DataFrame({"payload": [chat(" за   10 ")]})
        self.assertEqual(prepare_train(train, val)["target"].tolist(), ["10", "30"])
        self.assertNotEqual(dialogue_key(chat("30")), dialogue_key("[]"))
        self.assertEqual(len(train), 5)

    def test_only_exact_payload_matches_are_removed(self):
        texts = ["За 10", "за 10", "За  10", "12к", "12К"]
        train = pd.DataFrame({
            "chat_id": ["1", "2", "3", "4", "5"],
            "payload": [chat(t) for t in texts],
            "target": ["10", "10", "10", "12к", "12К"],
        })
        val = pd.DataFrame({"chat_id": ["6"], "payload": [chat("За 10")]})
        clean = prepare_train(train, val)
        self.assertEqual(clean["chat_id"].tolist(), ["2", "3", "4", "5"])
        self.assertEqual(clean["payload"].tolist(), train["payload"].tolist()[1:])
        self.assertEqual(dialogue_key(chat("за 10")), dialogue_key(chat("За  10")))


if __name__ == "__main__":
    unittest.main()
