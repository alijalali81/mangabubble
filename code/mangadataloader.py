# mangadataloader.py

from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset

# -----------------------------
# Polygon → Bounding Box
# -----------------------------
def polygon_to_bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


# -----------------------------
# Text Prompt Builder
# -----------------------------
def build_text_prompt(labels, mode="hybrid"):
    """
    labels: list of strings (onomatopoeia text)
    mode: "japanese", "category", "hybrid"
    """
    if mode == "japanese":
        return ", ".join(labels)

    if mode == "category":
        return "onomatopoeia"

    if mode == "hybrid":
        return ", ".join([f"onomatopoeia: {lbl}" for lbl in labels])

    raise ValueError(f"Unknown prompt mode: {mode}")


# -----------------------------
# Dataset Class
# -----------------------------
class MangaOnomatopoeiaDataset(Dataset):
    def __init__(self, pages, img_dir, transform=None, prompt_mode="hybrid"):
        """
        pages: parsed XML structure
        img_dir: path to images directory
        transform: DetectionTransforms instance
        prompt_mode: "japanese", "category", "hybrid"
        """
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.prompt_mode = prompt_mode

        # Filter pages:
        # 1. Must have at least one polygon
        # 2. Must have a corresponding image
        filtered = []
        for p in pages:
            if len(p["boxes"]) == 0:
                continue  # skip empty pages

            img_path = self.img_dir / f"{p['index']:03d}.jpg"
            if not img_path.exists():
                continue  # skip missing images

            filtered.append(p)

        self.pages = filtered

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, idx):
        page = self.pages[idx]
        img_path = self.img_dir / f"{page['index']:03d}.jpg"

        img = Image.open(img_path).convert("RGB")

        boxes = []
        labels = []
        polygons = []

        for box in page["boxes"]:
            poly = box["polygon"]

            # Safety: skip malformed polygons
            if len(poly) < 3:
                continue

            polygons.append(poly)
            boxes.append(polygon_to_bbox(poly))
            labels.append(box["text"])

        # Convert to tensor AFTER filtering
        boxes = torch.tensor(boxes, dtype=torch.float32)

        # Apply transforms
        if self.transform:
            img, boxes, polygons = self.transform(img, boxes, polygons)

        # Build text prompt
        prompt = build_text_prompt(labels, mode=self.prompt_mode)

        return {
            "image": img,
            "boxes": boxes,
            "labels": labels,
            "polygons": polygons,
            "page_index": page["index"],
            "prompt": prompt
        }


# -----------------------------
# Collate Function
# -----------------------------
def detection_collate_fn(batch):
    images = []
    boxes = []
    labels = []
    polygons = []
    page_indices = []
    prompts = []

    for sample in batch:
        images.append(sample["image"])
        boxes.append(sample["boxes"])
        labels.append(sample["labels"])
        polygons.append(sample["polygons"])
        page_indices.append(sample["page_index"])
        prompts.append(sample["prompt"])

    return {
        "images": images,
        "boxes": boxes,
        "labels": labels,
        "polygons": polygons,
        "page_indices": page_indices,
        "prompts": prompts
    }
