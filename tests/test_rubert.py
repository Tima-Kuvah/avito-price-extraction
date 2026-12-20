"""Проверки R1.1 без доступа к Hugging Face и перепискам."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

HAS_RUBERT = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


@unittest.skipUnless(HAS_RUBERT, "Нужны зависимости из requirements-rubert.txt")
class RuBertTests(unittest.TestCase):
    def test_early_stopping(self):
        from src.rubert.train import should_stop

        history = [
            {"epoch": epoch, "R1": {"Macro-F1": score},
             "R1+B6": {"Macro-F1": epoch / 10}, "R2": {"Macro-F1": 0.7}}
            for epoch, score in enumerate([0.7, 0.6, 0.8, 0.8, 0.75], start=1)
        ]
        self.assertFalse(should_stop(history[:4], "R1", 2))
        self.assertTrue(should_stop(history, "R1", 2))
        self.assertFalse(should_stop(history, "R1", 0))
        self.assertTrue(should_stop(history[:3], "R2", 2))

    def test_validation_loss_ignores_ambiguous_numbers(self):
        import torch
        from src.rubert.train import validation_loss

        dialogs = pd.DataFrame({"target": ["500", "NONE"]})
        items = pd.DataFrame({"dialog": [0, 0, 1], "text": ["500", "19", "12"]})
        logits = torch.tensor([[0., 2.], [0., 10.], [2., 0.]])
        expected = torch.nn.functional.cross_entropy(logits[[0, 2]], torch.tensor([1, 0]))
        self.assertAlmostEqual(validation_loss(logits, dialogs, items), expected.item())

    def test_oof_alignment(self):
        from src.rubert.evaluate import read_oof

        dialogs = pd.DataFrame({"chat_id": [f"0{i}" for i in range(5)]})
        items = pd.DataFrame({"fold": range(5), "dialog": range(5), "message_index": 0})
        with tempfile.TemporaryDirectory() as root:
            folders = []
            for fold in range(5):
                folder = Path(root) / str(fold)
                folder.mkdir()
                folders.append(folder)
                config = {"fold": fold, "smoke": False}
                (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
                (folder / "best_epoch.json").write_text('{"epoch": 1}', encoding="utf-8")
                pd.DataFrame({
                    "candidate_id": [fold], "chat_id": [f"0{fold}"],
                    "message_index": [0], "score": [fold / 5],
                }).to_csv(folder / "scores_1.csv", index=False)
            scores = read_oof(dialogs, items, folders[::-1])
            self.assertEqual(scores.tolist(), [0, 0.2, 0.4, 0.6, 0.8])
            with self.assertRaises(ValueError):
                read_oof(dialogs, items, folders[:4])
            with self.assertRaises(ValueError):
                read_oof(dialogs, items, folders + folders[:1])
            dialogs.loc[0, "chat_id"] = "changed"
            with self.assertRaises(ValueError):
                read_oof(dialogs, items, folders, epoch=1)

    def test_full_train_uses_all_labeled_candidates(self):
        from unittest.mock import patch
        from src.rubert.data import prepare_fold

        dialogs = pd.DataFrame({
            "payload": [json.dumps([{"side": False, "text": "500 и 19"}])] * 2,
            "vertical": ["Goods", "Goods"], "target": ["500", "NONE"],
        })
        with patch("src.rubert.data.load_train", return_value=(dialogs, pd.Series([0, 1]))):
            train, check, items = prepare_fold(None, None)
            self.assertEqual(train["label"].tolist(), [1, 0, 0])
            self.assertTrue(check.empty and items.empty)
            train, check, items = prepare_fold(None, 0)
            self.assertEqual(train["label"].tolist(), [0, 0])
            self.assertEqual(items["text"].tolist(), ["500", "19"])

    def test_ensemble_before_filter(self):
        from unittest.mock import patch
        from src.rubert.predict import ensemble_scores
        from src.ml import price_answers

        items = pd.DataFrame({
            "dialog": [0, 0], "text": ["15 тысяч", "16"],
            "scale": ["тысяч", ""], "value": [15000, 16],
        })
        dialogs = pd.DataFrame(index=[0, 1])
        parts = [pd.Series([0.9, 0.2]), pd.Series([0.7, 0.8])]
        with patch("src.rubert.predict.checkpoint_info", return_value=256), patch(
            "src.rubert.predict.score_checkpoint", side_effect=parts
        ):
            scores = ensemble_scores(items, ["a", "b"], 16, "cpu")
        self.assertEqual(scores.tolist(), [0.8, 0.5])
        self.assertEqual(price_answers(dialogs, items, scores).tolist(), ["15 тысяч", "NONE"])
        restored = price_answers(dialogs, items, scores, recover_scale=True)
        self.assertEqual(restored.tolist(), ["16", "NONE"])

    def test_crop(self):
        from src.rubert.data import crop_around_candidate

        ids = list(range(10))
        self.assertEqual(crop_around_candidate(ids, 0, 3), [0, 1, 2])
        self.assertEqual(crop_around_candidate(ids, 5, 3), [4, 5, 6])
        self.assertEqual(crop_around_candidate(ids, 9, 3), [7, 8, 9])
        with self.assertRaises(ValueError):
            crop_around_candidate(ids, 10, 3)
        with self.assertRaises(ValueError):
            crop_around_candidate([1, 1], 1, 2)

    def test_training_batch(self):
        import torch
        from transformers import BertTokenizerFast, DataCollatorWithPadding

        from src.rubert.data import MARKERS, encode_examples
        from src.rubert.train import build_model

        with tempfile.TemporaryDirectory() as folder:
            vocab = Path(folder) / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nза\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
            frame = pd.DataFrame({
                "input": ["[BUYER] [CAND]", "[SELLER] [NUM] [BUYER] за [CAND]"],
                "label": [0, 1],
            })
            examples = encode_examples(frame, tokenizer, max_length=6)
            batch = DataCollatorWithPadding(tokenizer)(examples)
            self.assertEqual(batch["attention_mask"].sum(dim=1).tolist(), [4, 6])
            cand_id = tokenizer.convert_tokens_to_ids("[CAND]")
            self.assertEqual((batch["input_ids"] == cand_id).sum(dim=1).tolist(), [1, 1])
            model = build_model(tokenizer, smoke=True)
            loss = model(**batch).loss
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertGreater(model.get_input_embeddings().weight.grad[cand_id].abs().sum(), 0)
