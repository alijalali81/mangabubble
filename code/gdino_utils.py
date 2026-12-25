"""Helpers for preparing Grounding DINO batches."""

import torch


def build_gdino_input(sample, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    images = [
        img.to(device) if torch.is_tensor(img) else img
        for img in sample["images"]
    ]
    boxes = [b.to(device) for b in sample["boxes"]]
    prompts = sample["prompts"]

    return {
        "images": images,
        "boxes": boxes,
        "captions": prompts,
        "page_indices": sample["page_indices"],
    }
