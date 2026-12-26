"""Helpers for preparing Grounding DINO batches."""

import torch


def resolve_device(device=None):
    """Return an explicit device, or pick cuda -> mps -> cpu automatically."""
    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_gdino_input(sample, device=None):
    device = resolve_device(device)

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
