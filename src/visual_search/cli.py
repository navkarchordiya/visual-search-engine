from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .demo_data import generate_demo_dataset
from .index import build_index
from .metrics import evaluate_retrieval
from .search import search_text
from .train import train_model

console = Console()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLIP-style visual search engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate-demo", help="Generate a synthetic image-caption dataset")
    p.add_argument("--out", default="data/demo")
    p.add_argument("--samples", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("train", help="Train the dual encoder")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="artifacts/model.pt")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--embed-dim", type=int, default=128)

    p = sub.add_parser("index", help="Build an image vector index")
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="artifacts/index.npz")

    p = sub.add_parser("search", help="Search images with a text query")
    p.add_argument("--query", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--top-k", type=int, default=5)

    p = sub.add_parser("evaluate", help="Evaluate text-to-image retrieval")
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--top-k", type=int, default=5)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "generate-demo":
        result = generate_demo_dataset(args.out, samples=args.samples, seed=args.seed)
        console.print_json(json.dumps(result))
        return 0

    if args.command == "train":
        result = train_model(args.data, args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, embed_dim=args.embed_dim)
        console.print_json(json.dumps(result))
        return 0

    if args.command == "index":
        result = build_index(args.data, args.checkpoint, args.out)
        console.print_json(json.dumps(result))
        return 0

    if args.command == "search":
        results = search_text(args.query, args.checkpoint, args.index, top_k=args.top_k)
        table = Table(title=f"Top matches for: {args.query}")
        table.add_column("Rank")
        table.add_column("Image")
        table.add_column("Caption")
        table.add_column("Score")
        for item in results:
            table.add_row(str(item["rank"]), item["image_path"], item["caption"], str(item["score"]))
        console.print(table)
        return 0

    if args.command == "evaluate":
        result = evaluate_retrieval(args.data, args.checkpoint, top_k=args.top_k)
        console.print_json(json.dumps(result))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
