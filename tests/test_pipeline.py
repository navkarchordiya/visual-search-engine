from pathlib import Path

from visual_search.demo_data import generate_demo_dataset
from visual_search.index import build_index
from visual_search.search import search_text
from visual_search.train import train_model


def test_visual_search_pipeline(tmp_path: Path):
    data_dir = tmp_path / "demo"
    generate_demo_dataset(data_dir, samples=24, seed=7)
    checkpoint = tmp_path / "model.pt"
    train_model(data_dir / "pairs.jsonl", checkpoint, epochs=1, batch_size=8, embed_dim=32)
    index_path = tmp_path / "index.npz"
    build_index(data_dir / "pairs.jsonl", checkpoint, index_path)
    results = search_text("red circle", checkpoint, index_path, top_k=3)
    assert len(results) == 3
    assert all("image_path" in r and "score" in r for r in results)
