from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .utils import read_jsonl, tokenize


class Vocabulary:
    def __init__(self, token_to_id: Dict[str, int] | None = None):
        self.token_to_id = token_to_id or {"<pad>": 0, "<unk>": 1}

    @classmethod
    def build(cls, texts: Sequence[str], min_freq: int = 1, max_size: int = 5000) -> "Vocabulary":
        counts = Counter()
        for text in texts:
            counts.update(tokenize(text))
        token_to_id = {"<pad>": 0, "<unk>": 1}
        for token, freq in counts.most_common(max_size - 2):
            if freq >= min_freq:
                token_to_id[token] = len(token_to_id)
        return cls(token_to_id)

    def encode(self, text: str, max_len: int = 24) -> list[int]:
        ids = [self.token_to_id.get(tok, 1) for tok in tokenize(text)[:max_len]]
        if not ids:
            ids = [1]
        ids = ids + [0] * max(0, max_len - len(ids))
        return ids[:max_len]

    def to_dict(self) -> Dict[str, int]:
        return dict(self.token_to_id)

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> "Vocabulary":
        return cls(dict(data))

    def __len__(self) -> int:
        return len(self.token_to_id)


class ImageTextDataset(Dataset):
    def __init__(self, jsonl_path: str | Path, vocab: Vocabulary | None = None, image_size: int = 64, max_len: int = 24):
        self.jsonl_path = Path(jsonl_path)
        self.records = read_jsonl(self.jsonl_path)
        self.base_dir = self.jsonl_path.parent
        self.image_size = image_size
        self.max_len = max_len
        self.vocab = vocab or Vocabulary.build([r["caption"] for r in self.records])

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, rel_path: str) -> torch.Tensor:
        path = self.base_dir / rel_path
        img = Image.open(path).convert("RGB").resize((self.image_size, self.image_size))
        arr = torch.tensor(np.asarray(img), dtype=torch.float32)
        arr = arr.permute(2, 0, 1) / 255.0
        return arr

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        return {
            "image": self._load_image(rec["image_path"]),
            "tokens": torch.tensor(self.vocab.encode(rec["caption"], self.max_len), dtype=torch.long),
            "caption": rec["caption"],
            "image_path": rec["image_path"],
        }
