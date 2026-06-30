from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import ImageTextDataset
from .index import load_checkpoint


@torch.no_grad()
def evaluate_retrieval(data_path: str | Path, checkpoint: str | Path, top_k: int = 5, batch_size: int = 64) -> dict:
    model, vocab, payload = load_checkpoint(checkpoint)
    dataset = ImageTextDataset(data_path, vocab=vocab, image_size=int(payload.get("image_size", 64)), max_len=int(payload.get("max_len", 24)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    image_embeddings = []
    text_embeddings = []
    for batch in loader:
        image_embeddings.append(model.image_encoder(batch["image"]))
        text_embeddings.append(model.text_encoder(batch["tokens"]))
    image_matrix = torch.cat(image_embeddings, dim=0)
    text_matrix = torch.cat(text_embeddings, dim=0)
    sim = text_matrix @ image_matrix.t()
    targets = torch.arange(sim.size(0))
    top1 = (sim.argmax(dim=1) == targets).float().mean().item()
    topk_idx = sim.topk(k=min(top_k, sim.size(1)), dim=1).indices
    topk = (topk_idx == targets.unsqueeze(1)).any(dim=1).float().mean().item()
    return {"items": len(dataset), "top_1_accuracy": round(top1, 4), f"top_{top_k}_accuracy": round(topk, 4)}
