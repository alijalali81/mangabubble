import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

class HungarianMatcher:
    def __init__(self, cost_bbox=1.0, cost_giou=1.0):
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    def giou(self, boxes1, boxes2):
        # boxes: [N,4] in xyxy
        x1 = torch.max(boxes1[:, None, 0], boxes2[:, 0])
        y1 = torch.max(boxes1[:, None, 1], boxes2[:, 1])
        x2 = torch.min(boxes1[:, None, 2], boxes2[:, 2])
        y2 = torch.min(boxes1[:, None, 3], boxes2[:, 3])

        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

        union = area1[:, None] + area2 - inter
        iou = inter / union

        # enclosing box
        xc1 = torch.min(boxes1[:, None, 0], boxes2[:, 0])
        yc1 = torch.min(boxes1[:, None, 1], boxes2[:, 1])
        xc2 = torch.max(boxes1[:, None, 2], boxes2[:, 2])
        yc2 = torch.max(boxes1[:, None, 3], boxes2[:, 3])

        area_c = (xc2 - xc1) * (yc2 - yc1)
        giou = iou - (area_c - union) / area_c
        return giou

    def __call__(self, pred_boxes, tgt_boxes):
        # pred_boxes: [num_queries, 4]
        # tgt_boxes: [num_gt, 4]

        if tgt_boxes.numel() == 0:
            return [], []

        # L1 cost
        cost_bbox = torch.cdist(pred_boxes, tgt_boxes, p=1)

        # GIoU cost
        giou = self.giou(pred_boxes, tgt_boxes)
        cost_giou = -giou  # maximize giou → minimize -giou

        # Combined cost
        C = self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
        C = C.cpu()

        row_ind, col_ind = linear_sum_assignment(C)
        return row_ind, col_ind
    

class SimpleGroundingLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, outputs, targets):
        """
        outputs: list of dicts from model (one per image)
        targets: list of dicts with 'boxes' per image (GT)
        """
        losses = []

        for out, tgt in zip(outputs, targets):
            logits = out["logits"]          # [num_queries, num_tokens]
            num_gt = tgt["boxes"].shape[0]

            if num_gt == 0:
                continue

            # Very naive: treat first num_gt queries as positives
            pos = torch.ones_like(logits[:num_gt])
            neg = torch.zeros_like(logits[num_gt:])

            loss_pos = self.bce(logits[:num_gt], pos)
            loss_neg = self.bce(logits[num_gt:], neg) if logits.shape[0] > num_gt else 0.0

            losses.append(loss_pos + loss_neg)

        if not losses:
            return torch.tensor(0.0, device=logits.device)

        return torch.stack(losses).mean()

class GroundingDINOLoss(nn.Module):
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
        outputs: list of dicts from model (one per image)
        targets: list of dicts with 'boxes' per image
        """
        total_loss = 0.0
        count = 0

        for out, tgt in zip(outputs, targets):
            pred_boxes = out["pred_boxes"].squeeze(0)   # [num_queries, 4]
            logits = out["logits"].squeeze(0)           # [num_queries, num_tokens]
            tgt_boxes = tgt["boxes"]                    # [num_gt, 4]

            if tgt_boxes.numel() == 0:
                continue

            # 1. Hungarian matching
            idx_pred, idx_tgt = self.matcher(pred_boxes, tgt_boxes)

            # 2. Box regression loss
            matched_pred = pred_boxes[idx_pred]
            matched_tgt = tgt_boxes[idx_tgt]

            loss_l1 = self.l1(matched_pred, matched_tgt)

            giou = self.matcher.giou(matched_pred, matched_tgt)
            loss_giou = 1 - giou.mean()

            # 3. Classification loss
            # Positive = matched queries
            pos_logits = logits[idx_pred]
            pos_targets = torch.ones_like(pos_logits)

            # Negative = unmatched queries
            neg_mask = torch.ones(logits.shape[0], dtype=bool)
            neg_mask[idx_pred] = False
            neg_logits = logits[neg_mask]
            neg_targets = torch.zeros_like(neg_logits)

            loss_cls = self.bce(pos_logits, pos_targets)
            if neg_logits.numel() > 0:
                loss_cls += self.bce(neg_logits, neg_targets)

            # Combine
            loss = (
                self.lambda_bbox * loss_l1 +
                self.lambda_giou * loss_giou +
                self.lambda_cls * loss_cls
            )

            total_loss += loss
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=pred_boxes.device)

        return total_loss / count