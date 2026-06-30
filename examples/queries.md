# Example queries

After running the demo pipeline, try:

```bash
python -m visual_search.cli search --query "red circle" --checkpoint artifacts/model.pt --index artifacts/index.npz --top-k 5
python -m visual_search.cli search --query "blue square" --checkpoint artifacts/model.pt --index artifacts/index.npz --top-k 5
python -m visual_search.cli search --query "green triangle" --checkpoint artifacts/model.pt --index artifacts/index.npz --top-k 5
```
