"""LoRA fine-tuning prototype for Grounding DINO on manga onomatopoeia."""

import argparse
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader

from annotations import parse_annotation
from gdino_loss import GroundingDINOLoss, build_targets
from gdino_utils import resolve_device
from gdino_wrapper import GroundingDINOWrapper
from mangadataloader import MangaOnomatopoeiaDataset, detection_collate_fn
from matcher import HungarianMatcher
from text_encoder import (
    DEFAULT_MODEL_ID,
    DEFAULT_TEXT_ENCODER,
    load_multilingual_gdino,
)
from transforms import DetectionTransforms


def create_lora_model(
    gdino: GroundingDINOWrapper,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.1,
    target_modules: str = "all-linear",
):
    """Wrap a Grounding DINO model with LoRA adapters."""
    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules,
        task_type=None,
    )
    lora_model = get_peft_model(gdino.model, lora_config)
    if hasattr(lora_model, "print_trainable_parameters"):
        lora_model.print_trainable_parameters()
    return lora_model


def train_lora(
    loader: DataLoader,
    num_epochs: int = 5,
    lr: float = 1e-4,
    device: str | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    text_encoder_id: str = DEFAULT_TEXT_ENCODER,
    output_dir: str | Path = "gdino_lora_adapter",
):
    device = resolve_device(device)

    model, processor = load_multilingual_gdino(
        model_id=model_id,
        text_encoder_id=text_encoder_id,
    )
    gdino = GroundingDINOWrapper(model, processor, device=device)

    gdino.model = create_lora_model(gdino).to(device)

    matcher = HungarianMatcher(cost_bbox=1.0, cost_giou=2.0)
    loss_fn = GroundingDINOLoss(matcher)

    trainable_params = [p for p in gdino.model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr)

    for epoch in range(num_epochs):
        gdino.model.train()
        total_loss = 0.0
        count = 0

        for batch in loader:
            outputs = gdino.forward(batch)
            targets = build_targets(batch, device)

            loss = loss_fn(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            count += 1

        avg_loss = total_loss / max(count, 1)
        print(f"[LoRA] Epoch {epoch + 1}/{num_epochs} - loss: {avg_loss:.4f}")

    gdino.model.save_pretrained(output_dir)
    print(f"Saved LoRA adapter to {output_dir}/")
    return gdino.model


def build_dataloader(data_root: Path, batch_size: int = 2, num_workers: int = 0):
    xml_path = data_root / "annotations" / "RisingGirl.xml"
    img_dir = data_root / "images" / "RisingGirl"

    pages = parse_annotation(xml_path)
    dataset = MangaOnomatopoeiaDataset(
        pages=pages,
        img_dir=img_dir,
        transform=DetectionTransforms(resize=(800, 800), augment=True),
        prompt_mode="category",
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
    )


def parse_args(argv=None):
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=root / "data",
        help="Directory containing annotations/ and images/ (gitignored).",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--text-encoder",
        default=DEFAULT_TEXT_ENCODER,
        help="BERT-compatible text encoder id (default: multilingual BERT).",
    )
    parser.add_argument("--output-dir", type=Path, default=root / "gdino_lora_adapter")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)

    loader = build_dataloader(args.data_root, batch_size=args.batch_size)
    if len(loader.dataset) == 0:
        raise SystemExit(
            f"No annotated pages found under {args.data_root}. "
            "Place the licensed dataset there before training."
        )

    train_lora(
        loader=loader,
        num_epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        model_id=args.model_id,
        text_encoder_id=args.text_encoder,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
