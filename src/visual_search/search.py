from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch

from .dataset import Vocabulary
from .index import load_checkpoint


@torch.no_grad()
def search_text(query: str, checkpoint: str | Path, index_path: str | Path, top_k: int = 5) -> List[dict]:
    model, vocab, payload = load_checkpoint(checkpoint)
    max_len = int(payload.get("max_len", 24))
    tokens = torch.tensor([vocab.encode(query, max_len)], dtype=torch.long)
    query_emb = model.text_encoder(tokens).cpu().numpy()[0].astype("float32")

    index = np.load(index_path, allow_pickle=True)
    embeddings = index["embeddings"].astype("float32")
    scores = embeddings @ query_emb
    order = np.argsort(-scores)[:top_k]
    data_dir = Path(str(index["data_dir"].item())) if "data_dir" in index.files else Path("")

    results = []
    for rank, i in enumerate(order, start=1):
        path = str(index["image_paths"][i])
        full_path = data_dir / path if data_dir else Path(path)
        results.append({
            "rank": rank,
            "image_path": str(full_path),
            "caption": str(index["captions"][i]),
            "score": round(float(scores[i]), 4),
        })
    return results
