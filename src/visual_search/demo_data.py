from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw

from .utils import set_seed, write_jsonl

COLORS = {
    "red": (220, 40, 40),
    "blue": (50, 90, 220),
    "green": (40, 170, 80),
    "yellow": (235, 200, 45),
    "purple": (150, 70, 180),
    "orange": (235, 130, 35),
}
SHAPES = ["circle", "square", "triangle", "star"]


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, color: tuple[int, int, int], size: int) -> None:
    margin = random.randint(10, 18)
    box = [margin, margin, size - margin, size - margin]
    if shape == "circle":
        draw.ellipse(box, fill=color)
    elif shape == "square":
        draw.rectangle(box, fill=color)
    elif shape == "triangle":
        draw.polygon([(size // 2, margin), (size - margin, size - margin), (margin, size - margin)], fill=color)
    elif shape == "star":
        cx, cy = size // 2, size // 2
        r1, r2 = size // 2 - margin, size // 5
        points = []
        import math
        for i in range(10):
            angle = -math.pi / 2 + i * math.pi / 5
            r = r1 if i % 2 == 0 else r2
            points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
        draw.polygon(points, fill=color)


def generate_demo_dataset(out_dir: str | Path, samples: int = 120, image_size: int = 64, seed: int = 42) -> dict:
    set_seed(seed)
    out_dir = Path(out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(samples):
        color_name, rgb = random.choice(list(COLORS.items()))
        shape = random.choice(SHAPES)
        bg = tuple(random.randint(235, 255) for _ in range(3))
        img = Image.new("RGB", (image_size, image_size), bg)
        draw = ImageDraw.Draw(img)
        _draw_shape(draw, shape, rgb, image_size)
        filename = f"img_{i:04d}.png"
        img.save(image_dir / filename)
        caption_templates = [
            f"{color_name} {shape} on light background",
            f"a {color_name} {shape}",
            f"simple {shape} colored {color_name}",
        ]
        records.append({"image_path": f"images/{filename}", "caption": random.choice(caption_templates), "color": color_name, "shape": shape})
    write_jsonl(out_dir / "pairs.jsonl", records)
    return {"data": str(out_dir / "pairs.jsonl"), "images": str(image_dir), "samples": samples}
