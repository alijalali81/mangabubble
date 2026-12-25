# matcher.py

import torch
from scipy.optimize import linear_sum_assignment


class HungarianMatcher:
    def __init__(self, cost_bbox: float = 1.0, cost_giou: float = 1.0):
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @staticmethod
    def box_area(boxes: torch.Tensor) -> torch.Tensor:
        return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)

    def giou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        # boxes: [N,4] xyxy
        x1 = torch.max(boxes1[:, None, 0], boxes2[:, 0])
        y1 = torch.max(boxes1[:, None, 1], boxes2[:, 1])
        x2 = torch.min(boxes1[:, None, 2], boxes2[:, 2])
        y2 = torch.min(boxes1[:, None, 3], boxes2[:, 3])

        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

        area1 = self.box_area(boxes1)
        area2 = self.box_area(boxes2)

        union = area1[:, None] + area2 - inter
        iou = inter / union.clamp(min=1e-6)

        xc1 = torch.min(boxes1[:, None, 0], boxes2[:, 0])
        yc1 = torch.min(boxes1[:, None, 1], boxes2[:, 1])
        xc2 = torch.max(boxes1[:, None, 2], boxes2[:, 2])
        yc2 = torch.max(boxes1[:, None, 3], boxes2[:, 3])

        area_c = (xc2 - xc1).clamp(min=0) * (yc2 - yc1).clamp(min=0)
        giou = iou - (area_c - union) / area_c.clamp(min=1e-6)
        return giou

    def __call__(self, pred_boxes: torch.Tensor, tgt_boxes: torch.Tensor):
        """
        pred_boxes: [Q,4]
        tgt_boxes: [N,4]
        returns:
          idx_pred: [M]
          idx_tgt: [M]
        """
        if tgt_boxes.numel() == 0:
            return (
                torch.empty(0, dtype=torch.long, device=pred_boxes.device),
                torch.empty(0, dtype=torch.long, device=pred_boxes.device),
            )

        cost_bbox = torch.cdist(pred_boxes, tgt_boxes, p=1)  # [Q,N]
        giou = self.giou(pred_boxes, tgt_boxes)              # [Q,N]
        cost_giou = -giou

        C = self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
        C = C.detach().cpu()

        row_ind, col_ind = linear_sum_assignment(C)
        return (
            torch.as_tensor(row_ind, dtype=torch.long, device=pred_boxes.device),
            torch.as_tensor(col_ind, dtype=torch.long, device=pred_boxes.device),
        )
