"""Matching and auxiliary losses for Grounding DINO outputs.

Grounding DINO predicts boxes as normalized ``(cx, cy, w, h)`` tensors, while
the dataset produces ``(x1, y1, x2, y2)`` boxes in resized-image pixels.  The
loss below converts predictions to pixel coordinates before matching.
"""

import torch
import torch.nn as nn

from matcher import HungarianMatcher

__all__ = [
    "HungarianMatcher",
    "SimpleGroundingLoss",
    "GroundingDINOLoss",
    "build_targets",
    "cxcywh_to_xyxy_pixels",
]


def build_targets(batch, device):
    """Attach image sizes to batch boxes so predictions can be rescaled."""
    targets = []
    images = batch.get("images", [])

    for i, boxes in enumerate(batch["boxes"]):
        if i >= len(images):
            raise ValueError("Each target box tensor needs a matching image.")

        image = images[i]
        if hasattr(image, "size") and isinstance(image.size, tuple):
            width, height = image.size
        elif torch.is_tensor(image):
            height, width = image.shape[-2:]
        else:
            height, width = image.shape[:2]

        targets.append(
            {
                "boxes": boxes.to(device=device, dtype=torch.float32),
                "size": torch.tensor(
                    [width, height], dtype=torch.float32, device=device
                ),
            }
        )

    return targets


def cxcywh_to_xyxy_pixels(pred_boxes, image_size):
    """Convert normalized ``cxcywh`` boxes to pixel-space ``xyxy`` boxes.

    ``image_size`` must be a tensor containing ``[width, height]``.
    """
    cx, cy, w, h = pred_boxes.unbind(-1)
    xyxy = torch.stack(
        [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1
    )
    scale = image_size.to(device=xyxy.device, dtype=xyxy.dtype).repeat(2)
    return xyxy * scale


class SimpleGroundingLoss(nn.Module):
    """Naive query-level BCE loss kept for the original exploratory notebook."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, outputs, targets):
        """
        outputs: list of dicts from the model (one per image)
        targets: list of dicts with 'boxes' per image (GT)
        """
        if not outputs:
            return torch.zeros(())

        losses = []
        for out, tgt in zip(outputs, targets):
            logits = out["logits"]
            if logits.dim() == 3:
                logits = logits.squeeze(0)
            num_gt = tgt["boxes"].shape[0]

            if num_gt == 0 or logits.shape[0] == 0:
                continue

            num_pos = min(num_gt, logits.shape[0])
            pos = torch.ones_like(logits[:num_pos])
            loss = self.bce(logits[:num_pos], pos)

            if logits.shape[0] > num_pos:
                neg = torch.zeros_like(logits[num_pos:])
                loss = loss + self.bce(logits[num_pos:], neg)

            losses.append(loss)

        if not losses:
            device = outputs[0]["logits"].device
            return torch.zeros((), device=device)

        return torch.stack(losses).mean()


class GroundingDINOLoss(nn.Module):
    """A compact Hungarian-matching loss for Grounding DINO fine-tuning.

    This is a research prototype.  It matches queries to boxes with L1 + GIoU
    cost and applies token-level BCE to matched and unmatched queries.  It is
    intentionally simpler than the official Grounding DINO criterion.
    """

    def __init__(self, matcher, lambda_bbox=5.0, lambda_giou=2.0, lambda_cls=1.0):
        super().__init__()
        self.matcher = matcher
        self.l1 = nn.L1Loss()
        self.bce = nn.BCEWithLogitsLoss()
        self.lambda_bbox = lambda_bbox
        self.lambda_giou = lambda_giou
        self.lambda_cls = lambda_cls

    def forward(self, outputs, targets):
        """
        outputs: list of dicts from the model (one per image)
        targets: list of dicts with 'boxes' and 'size' per image
        """
        if not outputs:
            return torch.zeros(())

        total_loss = torch.zeros(
            (), device=outputs[0]["pred_boxes"].device,
            dtype=outputs[0]["pred_boxes"].dtype,
        )
        count = 0

        for out, tgt in zip(outputs, targets):
            pred_boxes = out["pred_boxes"].reshape(-1, 4)
            logits = out["logits"]
            if logits.dim() == 3:
                logits = logits.squeeze(0)
            logits = logits.reshape(pred_boxes.shape[0], -1)

            tgt_boxes = tgt["boxes"].to(
                device=pred_boxes.device, dtype=pred_boxes.dtype
            ).reshape(-1, 4)

            if tgt_boxes.numel() == 0 or pred_boxes.shape[0] == 0:
                continue
            if "size" not in tgt:
                raise ValueError(
                    "GroundingDINOLoss targets must include an image 'size' "
                    "[width, height] to decode normalized predictions."
                )

            image_size = tgt["size"].to(
                device=pred_boxes.device, dtype=pred_boxes.dtype
            )
            pred_pixels = cxcywh_to_xyxy_pixels(pred_boxes, image_size)

            # 1. Hungarian matching
            idx_pred, idx_tgt = self.matcher(pred_pixels, tgt_boxes)

            # 2. Matched box regression losses
            matched_pred = pred_pixels[idx_pred]
            matched_tgt = tgt_boxes[idx_tgt]
            loss_l1 = self.l1(matched_pred, matched_tgt)

            giou_matrix = self.matcher.giou(pred_pixels, tgt_boxes)
            matched_giou = giou_matrix[idx_pred, idx_tgt]
            loss_giou = (1.0 - matched_giou).mean()

            # 3. Token-level classification loss
            pos_logits = logits[idx_pred]
            pos_targets = torch.ones_like(pos_logits)

            neg_mask = torch.ones(
                logits.shape[0], dtype=torch.bool, device=logits.device
            )
            neg_mask[idx_pred] = False
            neg_logits = logits[neg_mask]

            loss_cls = self.bce(pos_logits, pos_targets)
            if neg_logits.numel() > 0:
                loss_cls = loss_cls + self.bce(
                    neg_logits, torch.zeros_like(neg_logits)
                )

            loss = (
                self.lambda_bbox * loss_l1
                + self.lambda_giou * loss_giou
                + self.lambda_cls * loss_cls
            )
            total_loss = total_loss + loss
            count += 1

        if count == 0:
            return torch.zeros(
                (), device=outputs[0]["pred_boxes"].device,
                dtype=outputs[0]["pred_boxes"].dtype,
            )

        return total_loss / count
