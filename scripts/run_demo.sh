#!/usr/bin/env bash
set -euo pipefail
python -m visual_search.cli generate-demo --out data/demo --samples 120
python -m visual_search.cli train --data data/demo/pairs.jsonl --out artifacts/model.pt --epochs 8
python -m visual_search.cli index --data data/demo/pairs.jsonl --checkpoint artifacts/model.pt --out artifacts/index.npz
python -m visual_search.cli search --query "red circle" --checkpoint artifacts/model.pt --index artifacts/index.npz --top-k 5
python -m visual_search.cli evaluate --data data/demo/pairs.jsonl --checkpoint artifacts/model.pt --top-k 5
