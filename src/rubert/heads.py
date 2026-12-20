"""Общий энкодер RuBERT и отдельная линейная голова для Services."""

import torch
from torch import nn
from transformers import BertForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput


class BertWithServicesHead(BertForSequenceClassification):
    def __init__(self, config, extended=None):
        super().__init__(config)
        if extended is not None:
            config.extended = extended
        width = config.hidden_size
        if getattr(config, "extended", False):
            width += 1
            self.classifier = nn.Linear(width, config.num_labels)
        self.services_classifier = nn.Linear(width, config.num_labels)
        self.config.services_head = True
        self.post_init()

    def forward(self, input_ids, is_service, attention_mask=None, token_type_ids=None, labels=None,
                log_amount=None):
        encoded = self.bert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            return_dict=True,
        )
        pooled = self.dropout(encoded.pooler_output)
        if getattr(self.config, "extended", False):
            if log_amount is None:
                raise ValueError("Для расширенной R1-S нужна величина кандидата")
            pooled = torch.cat([pooled, log_amount.to(pooled).reshape(-1, 1)], dim=1)
        mask = is_service.bool()
        # Неиспользуемая голова не должна получить обновление AdamW даже через weight decay.
        if mask.all():
            logits = self.services_classifier(pooled)
        elif not mask.any():
            logits = self.classifier(pooled)
        else:
            logits = torch.where(
                mask[:, None], self.services_classifier(pooled), self.classifier(pooled)
            )
        # В R1 считаем потери по кандидатам. Для R2 их вычисляет ranking.training_loss.
        loss = None if labels is None else nn.functional.cross_entropy(logits, labels)
        return SequenceClassifierOutput(loss=loss, logits=logits)
