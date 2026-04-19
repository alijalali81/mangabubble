import torch

def build_gdino_input(sample, device=None):
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    images = [img.to(device) for img in sample["images"]]
    boxes = [b.to(device) for b in sample["boxes"]]
    prompts = sample["prompts"]

    return {
        "images": images,
        "boxes": boxes,
        "captions": prompts,
        "page_indices": sample["page_indices"]
    }