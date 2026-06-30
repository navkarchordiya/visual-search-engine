# Visual Search Engine - Multimodal Learning Research

CLIP-style multimodal retrieval engine for text-to-image search using dual encoders, shared embeddings, contrastive learning, and vector similarity search.

The repository includes an end-to-end CPU-friendly pipeline: generate a demo image-text dataset, train a dual encoder with symmetric contrastive loss, build an image embedding index, and search images with natural-language queries.

## Highlights

- CLIP-style architecture with separate image and text encoders mapped into a shared embedding space.
- Symmetric InfoNCE contrastive loss for image-text alignment.
- Vector similarity search using normalized embeddings and cosine similarity.
- Top-k retrieval evaluation for model validation.
- Complete CLI, tests, Dockerfile, demo data generator, and GitHub Actions workflow.

## Architecture

```text
Image + caption pairs
  -> image encoder CNN
  -> text encoder token embeddings
  -> shared embedding projection
  -> contrastive training
  -> image vector index
  -> text query retrieval
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m visual_search.cli generate-demo --out data/demo --samples 120
python -m visual_search.cli train --data data/demo/pairs.jsonl --out artifacts/model.pt --epochs 8
python -m visual_search.cli index --data data/demo/pairs.jsonl --checkpoint artifacts/model.pt --out artifacts/index.npz
python -m visual_search.cli search --query "red circle" --checkpoint artifacts/model.pt --index artifacts/index.npz --top-k 5
```

Expected output:

```text
Top matches for: red circle
1. data/demo/images/img_0003.png | red circle on light background | score=0.812
2. data/demo/images/img_0042.png | crimson round object | score=0.774
...
```

## Evaluate retrieval

```bash
python -m visual_search.cli evaluate --data data/demo/pairs.jsonl --checkpoint artifacts/model.pt --top-k 5
```

Metrics include top-1 and top-5 retrieval accuracy. On the toy demo dataset, results vary because images are generated randomly, but top-k accuracy should improve after training.

## Docker

```bash
docker build -t visual-search-engine .
docker run --rm -v "$PWD:/workspace" visual-search-engine \
  generate-demo --out data/demo --samples 120
```

## Repository structure

```text
src/visual_search/      Model, dataset, training, indexing, search, CLI
scripts/                Convenience scripts
configs/                Default training config
examples/               Example queries and output format
artifacts/              Saved models and vector indexes, ignored by git
data/                   Demo datasets, ignored by git
.github/workflows/      CI tests
```

## Why this matters

Text-to-image search is useful for e-commerce discovery, media asset search, enterprise document retrieval, and internal knowledge systems where users describe what they need in natural language instead of browsing folders manually.

## Notes

This repository is a clean educational implementation of CLIP-style retrieval. It does not download pretrained CLIP weights by default, so it can run in CPU-only and offline environments for demonstrations and testing. The code is modular, so the image and text encoders can be replaced with pretrained CLIP/OpenCLIP encoders later.
