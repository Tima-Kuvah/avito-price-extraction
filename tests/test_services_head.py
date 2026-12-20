"""Проверка маршрутизации кандидатов по двум головам без загрузки весов."""

import importlib.util
import tempfile
import unittest

import pandas as pd

HAS_RUBERT = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


@unittest.skipUnless(HAS_RUBERT, "Нужны зависимости из requirements-rubert.txt")
class ServicesHeadTests(unittest.TestCase):
    def test_extended_context(self):
        import json
        from src.rubert.data import candidate_texts

        messages = [{"side": side, "text": text} for side, text in [
            (False, "лишнее"), (True, "цена 500"), (False, "а если"),
            (False, "400"), (False, "заберу"), (True, "да"), (False, "позже"),
        ]]
        dialogs = pd.DataFrame({"payload": [json.dumps(messages)]})
        items = pd.DataFrame({"dialog": [0], "message_index": [3], "context": ["[CAND]"]}, index=[7])
        text = candidate_texts(dialogs, items, extended=True).at[7]
        self.assertEqual(text, "[SELLER] цена [NUM] [BUYER] а если [BUYER] [CAND] [BUYER] заберу [SELLER] да")

    def test_extended_amount(self):
        import torch
        from src.rubert.heads import BertWithServicesHead

        model = BertWithServicesHead(self.model.config, extended=True).eval()
        with torch.no_grad():
            for layer in (model.classifier, model.services_classifier):
                layer.weight.zero_()
                layer.bias.zero_()
                layer.weight[1, -1] = 1
        result = model(self.ids, torch.tensor([1, 0]), log_amount=torch.tensor([2., 4.]))
        torch.testing.assert_close(result.logits, torch.tensor([[0., 2.], [0., 4.]]))

    def setUp(self):
        import torch
        from transformers import BertConfig
        from src.rubert.heads import BertWithServicesHead

        torch.manual_seed(42)
        self.model = BertWithServicesHead(BertConfig(
            vocab_size=32, hidden_size=12, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=24,
        ))
        self.ids = torch.tensor([[1, 2, 3], [1, 4, 3]])

    def test_routing_and_reload(self):
        import torch
        from src.rubert.heads import BertWithServicesHead

        self.model.eval()
        with torch.no_grad():
            self.model.classifier.weight.zero_()
            self.model.classifier.bias.copy_(torch.tensor([3., 1.]))
            self.model.services_classifier.weight.zero_()
            self.model.services_classifier.bias.copy_(torch.tensor([1., 5.]))
        with tempfile.TemporaryDirectory() as path:
            self.model.save_pretrained(path)
            restored = BertWithServicesHead.from_pretrained(path, local_files_only=True)
            self.assertTrue(restored.config.services_head)
            result = restored(self.ids, is_service=torch.tensor([1, 0]))
            torch.testing.assert_close(result.logits, torch.tensor([[1., 5.], [3., 1.]]))

    def test_r1_gradients(self):
        import torch

        model = self.model
        for service in (True, False):
            model.zero_grad(set_to_none=True)
            mask = torch.tensor([service, service])
            model(self.ids, is_service=mask, labels=torch.tensor([1, 0])).loss.backward()
            active, other = (model.services_classifier, model.classifier) if service else (
                model.classifier, model.services_classifier)
            self.assertIsNone(other.weight.grad)
            self.assertGreater(active.weight.grad.abs().sum(), 0)
            self.assertGreater(model.bert.pooler.dense.weight.grad.abs().sum(), 0)

    def test_r2_mixed_batch(self):
        import torch
        from transformers import BatchEncoding
        from src.rubert.ranking import training_loss

        def collate(examples):
            return BatchEncoding({
                "input_ids": torch.tensor([row[0] for row in examples]),
                "is_service": torch.tensor([row[1] for row in examples]),
            })

        batch = [([([1, 2, 3], 1), ([1, 4, 3], 1)], [1, 2], 1),
                 ([([1, 7, 3], 0)], [1], 0)]
        loss = training_loss(self.model, batch, collate, "cpu", 2)
        loss.backward()
        for layer in (self.model.classifier, self.model.services_classifier, self.model.bert.pooler.dense):
            self.assertGreater(layer.weight.grad.abs().sum(), 0)

    def test_unknown_category(self):
        from src.rubert.data import encode_examples

        for frame in (pd.DataFrame({"input": ["test"]}), pd.DataFrame({"vertical": ["Unknown"]})):
            with self.assertRaises(ValueError):
                encode_examples(frame, None, 256, services_head=True)
