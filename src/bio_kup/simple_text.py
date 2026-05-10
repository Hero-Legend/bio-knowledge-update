from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import torch
from torch import nn


class SimpleTokenizer:
    def __init__(self, vocab_size: int = 8192) -> None:
        self._vocab_size = vocab_size
        self.pad_token_id = 0
        self.cls_token_id = 1

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text.lower())

    def _encode_text(self, text: str, max_length: int) -> list[int]:
        token_ids = [self.cls_token_id]
        for token in self._tokenize(text):
            token_ids.append(2 + (hash(token) % (self._vocab_size - 2)))
            if len(token_ids) >= max_length:
                break
        return token_ids[:max_length]

    def __call__(
        self,
        texts: str | list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
        return_tensors: str | None = None,
    ) -> dict[str, torch.Tensor]:
        del truncation
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self._encode_text(text, max_length) for text in texts]
        target_length = max(len(item) for item in encoded) if encoded else max_length
        if padding:
            target_length = min(max_length, target_length)
        input_ids = []
        attention_mask = []
        for item in encoded:
            item = item[:target_length]
            pad_len = target_length - len(item)
            input_ids.append(item + [self.pad_token_id] * pad_len)
            attention_mask.append([1] * len(item) + [0] * pad_len)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        raise ValueError("SimpleTokenizer currently supports return_tensors='pt' only.")

    def save_pretrained(self, output_dir: str | Path) -> None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        metadata = {"tokenizer_type": "simple_hash", "vocab_size": self._vocab_size}
        (output_path / "simple_tokenizer.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


class SimpleEncoder(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.projection = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        del attention_mask
        hidden = self.embeddings(input_ids)
        hidden = self.projection(hidden)
        hidden = self.activation(hidden)
        hidden = self.norm(hidden)
        return SimpleNamespace(last_hidden_state=hidden)
