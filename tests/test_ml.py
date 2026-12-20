import json
import unittest

import pandas as pd

from src.ml import (
    candidate_rows, collect_neighbors, local_context, predict_b43_v8, price_answers, restore_scale,
)
from src.predict import DEFAULT_VERSION
from src.prices import currency_pattern_v8


class FinalModelTests(unittest.TestCase):
    def test_v8_candidate_and_seller_context(self):
        self.assertEqual(DEFAULT_VERSION, "r3.4")
        messages = [
            {"side": True, "text": "Цена 1'600'000 руб."},
            {"side": False, "text": "За 1’200’000 в 19 заберу"},
            {"side": True, "text": "Минимум 1'5 млн"},
        ]
        test = pd.DataFrame({"payload": [json.dumps(messages)]})
        items = candidate_rows(test, pattern=currency_pattern_v8)
        self.assertEqual(items["text"].tolist(), ["1’200’000", "19"])
        self.assertEqual(items.iloc[0]["context"], "За [CAND] в [NUM] заберу")
        neighbors = collect_neighbors(test, items, pattern=currency_pattern_v8)
        self.assertTrue(neighbors["prev_seller"].eq("Цена [NUM] руб.").all())
        self.assertTrue(neighbors["next_seller"].eq("Минимум [NUM] млн").all())

    def test_local_context(self):
        text = "Завтра к [NUM], за [CAND] рублей сможете сделать доставку?"
        self.assertEqual(local_context(text), "к [NUM] за [CAND] рублей сможете сделать")
        self.assertEqual(local_context("[CAND]?"), "[CAND]")

    def test_recovery_after_filter(self):
        table = pd.DataFrame(index=[0, 1])
        items = pd.DataFrame({
            "dialog": [0, 0, 0],
            "text": ["15 тысяч", "16", "18"],
            "scale": ["тысяч", "", ""],
            "value": [15000, 16, 18],
        })
        scores = pd.Series([0.95, 0.5, 0.49])
        self.assertEqual(price_answers(table, items, scores).tolist(), ["15 тысяч", "NONE"])
        restored = price_answers(table, items, scores, recover_scale=True)
        self.assertEqual(restored.tolist(), ["16", "NONE"])

    def test_scale_recovery(self):
        items = pd.DataFrame({
            "dialog": [0, 0, 0, 1, 1, 2, 2],
            "scale": ["к", "", "", "млн", "к", "млн", ""],
            "value": [16000, 20, 21, 1000000, 1100, 9000000, 10],
        })
        self.assertEqual(restore_scale(items)["value"].tolist(),
                         [16000, 20000, 21, 1000000, 1100, 9000000, 10000000])
        self.assertEqual(items.loc[1, "value"], 20)

    def test_no_buyer_candidates(self):
        test = pd.DataFrame({"payload": ['[]', '[{"side": true, "text": "500"}]']})
        result = predict_b43_v8(pd.DataFrame(), test)
        self.assertEqual(result.tolist(), ["NONE", "NONE"])
