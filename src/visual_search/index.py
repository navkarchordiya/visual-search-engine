from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import ImageTextDataset, Vocabulary
from .models import DualEncoder


def load_checkpoint(checkpoint: str | Path) -> tuple[DualEncoder, Vocabulary, dict]:
    payload = torch.load(checkpoint, map_location="cpu")
    vocab = Vocabulary.from_dict(payload["vocab"])
    model = DualEncoder(vocab_size=len(vocab), embed_dim=int(payload.get("embed_dim", 128)))
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, vocab, payload


@torch.no_grad()
def build_index(data_path: str | Path, checkpoint: str | Path, out_path: str | Path, batch_size: int = 64) -> dict:
    model, vocab, payload = load_checkpoint(checkpoint)
    dataset = ImageTextDataset(data_path, vocab=vocab, image_size=int(payload.get("image_size", 64)), max_len=int(payload.get("max_len", 24)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    embeddings = []
    image_paths = []
    captions = []
    for batch in loader:
        emb = model.image_encoder(batch["image"])
        embeddings.append(emb.cpu().numpy())
        image_paths.extend(batch["image_path"])
        captions.extend(batch["caption"])

    matrix = np.concatenate(embeddings, axis=0).astype("float32")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, embeddings=matrix, image_paths=np.array(image_paths), captions=np.array(captions), data_dir=str(Path(data_path).parent))
    return {"index": str(out_path), "items": int(matrix.shape[0]), "dim": int(matrix.shape[1])}
