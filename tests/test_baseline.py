import json
import unittest

import pandas as pd

from src.metrics import avito_scores
from src.prices import extract_candidates, predict_price
from src.splits import dialogue_key, prepare_train


def chat(text):
    return json.dumps([{"side": False, "text": text}])


class BaselineTests(unittest.TestCase):
    def test_exact_fragment(self):
        self.assertEqual(predict_price(chat("500 или 12,5 К руб.?")), "12,5 К руб.")
        self.assertEqual(predict_price(chat("1.5 млн или 1700 тысяч")), "1700 тысяч")
        self.assertEqual(predict_price(chat("5к или 5 000")), "5к")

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
        self.assertEqual(prepare_train(train, val)["target"].tolist(), ["30"])
        self.assertNotEqual(dialogue_key(chat("30")), dialogue_key("[]"))
        self.assertEqual(len(train), 5)


if __name__ == "__main__":
    unittest.main()
