"""Проверки R3 на вымышленных суммах."""

import importlib.util
import unittest
from decimal import Decimal

import pandas as pd


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "transformers", "catboost")),
                     "Нужны зависимости RuBERT и CatBoost")
class R3Tests(unittest.TestCase):
    def setUp(self):
        self.dialogs = pd.DataFrame({"vertical": ["Goods", "Services", "Realty"]})
        self.items = pd.DataFrame({
            "dialog": [0, 0, 0, 1], "message_index": [1, 2, 2, 0],
            "text": ["15 000", "16", "19", "16"], "scale": [""] * 4,
            "value": list(map(Decimal, ["15000", "16", "19", "16"])),
        })
        self.scores = pd.Series([0.95, 0.9, 0.01, 0.2])

    def test_features_use_only_same_dialog(self):
        from src.rubert.r3 import features
        x = features(self.dialogs, self.items, self.scores)
        self.assertEqual(x.b6_winner.tolist(), [0, 1, 0, 0])
        self.assertEqual(x.repeats.tolist(), [1, 1, 1, 1])
        self.assertEqual(x.accepted.tolist(), [2, 2, 2, 0])
        self.assertTrue(pd.isna(x.loc[3, "distance_to_max"]))
        self.assertEqual(self.items.loc[1, "value"], 16)

    def test_misaligned_scores(self):
        from src.rubert.r3 import features
        with self.assertRaises(ValueError):
            features(self.dialogs, self.items, self.scores[::-1])

    def test_catboost_handles_missing_prices(self):
        from src.rubert.r3 import features, fit
        x = features(self.dialogs, self.items, self.scores)
        model = fit(x, pd.Series([0, 1, 0, 0], dtype="Int64"))
        p = pd.Series(model.predict_proba(x)[:, 1])
        self.assertTrue(p.between(0, 1).all())

    def test_exact_text_and_none(self):
        from src.rubert.r3 import answers
        result = answers(self.dialogs, self.items, self.scores, 0.35)
        self.assertEqual(result.tolist(), ["15 000", "NONE", "NONE"])
