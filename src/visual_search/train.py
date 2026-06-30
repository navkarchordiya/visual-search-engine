from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from .dataset import ImageTextDataset
from .models import DualEncoder, contrastive_loss
from .utils import set_seed


def train_model(
    data_path: str | Path,
    out_path: str | Path,
    *,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    embed_dim: int = 128,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    dataset = ImageTextDataset(data_path)
    train_size = max(1, int(0.9 * len(dataset)))
    val_size = len(dataset) - train_size
    train_ds, _ = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = DualEncoder(vocab_size=len(dataset.vocab), embed_dim=embed_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        steps = 0
        for batch in loader:
            _, _, logits = model(batch["image"], batch["tokens"])
            loss = contrastive_loss(logits)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        avg_loss = total / max(1, steps)
        history.append({"epoch": epoch, "loss": round(avg_loss, 4)})

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "vocab": dataset.vocab.to_dict(),
        "embed_dim": embed_dim,
        "image_size": dataset.image_size,
        "max_len": dataset.max_len,
        "history": history,
    }, out_path)
    return {"checkpoint": str(out_path), "history": history, "vocab_size": len(dataset.vocab)}
