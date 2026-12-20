"""Ранжирование фрагментов внутри диалога без загрузки весов."""

import importlib.util
import unittest

import pandas as pd

HAS_RUBERT = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


@unittest.skipUnless(HAS_RUBERT, "Нужны зависимости из requirements-rubert.txt")
class RankingTests(unittest.TestCase):
    def setUp(self):
        self.dialogs = pd.DataFrame({"target": ["16", "NONE", "500", "NONE"]})
        self.items = pd.DataFrame({
            "dialog": [0, 0, 0, 1, 2],
            "text": ["15 тысяч", "16", "16", "19", "500 руб"],
        }, index=[2, 4, 6, 8, 10])

    def test_duplicates_and_missing_target(self):
        import torch
        from src.rubert.ranking import answers, groups, rank_scores

        g = groups(self.items, self.dialogs)
        self.assertEqual([x.target for x in g], [2, 0, None])
        self.assertEqual(g[0].options, [1, 2, 2])
        logits = torch.tensor([[0., 0.1], [0., -1.], [0., 0.2], [0., -3.], [0., 1.]])
        scores, loss = rank_scores(logits, self.items, self.dialogs)
        self.assertEqual(scores.at[4, "score"], scores.at[6, "score"])
        self.assertAlmostEqual(scores.loc[[2, 4], "score"].sum() + scores.at[2, "p_none"], 1.)
        self.assertLess(scores.at[4, "score"], 0.5)
        self.assertEqual(answers(self.dialogs, self.items, scores).tolist(),
                         ["16", "NONE", "500 руб", "NONE"])
        # Третий диалог участвует в метрике, но v8 пропустила точный ответ.
        expected = (-torch.tensor([0., 0.1, 0.2]).log_softmax(0)[2]
                    -torch.tensor([0., -3.]).log_softmax(0)[0]) / 2
        self.assertAlmostEqual(loss, expected.item())

    def test_all_empty_and_ties(self):
        import torch
        from src.rubert.ranking import rank_scores, answers

        for items in (self.items, self.items.iloc[:0]):
            scores, _ = rank_scores(torch.zeros(len(items), 2), items)
            self.assertTrue(answers(self.dialogs, items, scores).eq("NONE").all())

    def test_chunks_preserve_loss_and_gradients(self):
        import torch
        from types import SimpleNamespace
        from transformers import BatchEncoding
        from src.rubert.ranking import training_loss

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(1, 2)

            def forward(self, x):
                return SimpleNamespace(logits=self.layer(x))

        def collate(rows):
            return BatchEncoding({"x": torch.tensor(rows).float().reshape(-1, 1)})

        model = TinyModel()
        batch = [([1, 2, 3], [1, 2, 2], 2), ([4], [1], 0)]
        loss = training_loss(model, batch, collate, "cpu", 8)
        loss.backward()
        reference = model.layer.weight.grad.clone()
        model.zero_grad()
        partial = training_loss(model, batch, collate, "cpu", 2)
        partial.backward()
        torch.testing.assert_close(loss, partial)
        torch.testing.assert_close(model.layer.weight.grad, reference)

    def test_ambiguous_candidates_participate(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from src.rubert.ranking import prepare

        dialogs = self.dialogs.assign(fold=[1, 1, 1, 0])
        examples = [{"input_ids": [i]} for i in self.items.index]
        args = SimpleNamespace(prepared=True, fold=0, max_length=256)
        with patch("src.rubert.bundle.read_all", return_value=(examples, dialogs, self.items)):
            train, _, check, _ = prepare(args, None)
        self.assertEqual(len(train), 2)
        self.assertEqual(len(train[0][0]), 3)
        self.assertEqual(train[1][2], 0)
        self.assertEqual(check.index.tolist(), [3])
