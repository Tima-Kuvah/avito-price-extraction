import json
import unittest

import pandas as pd

from src.ml import candidate_rows, collect_neighbors, predict_b43_v8
from src.predict import DEFAULT_VERSION
from src.prices import currency_pattern_v8


class FinalModelTests(unittest.TestCase):
    def test_v8_candidate_and_seller_context(self):
        self.assertEqual(DEFAULT_VERSION, "b4.3-v8")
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

    def test_no_buyer_candidates(self):
        test = pd.DataFrame({"payload": ['[]', '[{"side": true, "text": "500"}]']})
        result = predict_b43_v8(pd.DataFrame(), test)
        self.assertEqual(result.tolist(), ["NONE", "NONE"])
