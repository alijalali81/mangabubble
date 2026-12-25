import torch

from matcher import HungarianMatcher


def test_giou_identical_boxes_is_one():
    matcher = HungarianMatcher()
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])

    giou = matcher.giou(boxes, boxes)

    assert torch.allclose(torch.diagonal(giou), torch.ones(2), atol=1e-6)


def test_giou_disjoint_boxes_is_negative():
    matcher = HungarianMatcher()
    boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    boxes2 = torch.tensor([[2.0, 2.0, 3.0, 3.0]])

    giou = matcher.giou(boxes1, boxes2)

    assert giou.shape == (1, 1)
    assert torch.allclose(giou, torch.tensor([[-7.0 / 9.0]]), atol=1e-6)


def test_giou_does_not_divide_by_zero_for_degenerate_boxes():
    matcher = HungarianMatcher()
    boxes = torch.tensor([[1.0, 1.0, 1.0, 1.0]])

    giou = matcher.giou(boxes, boxes)

    assert torch.isfinite(giou).all()


def test_matcher_assigns_nearest_targets():
    matcher = HungarianMatcher(cost_bbox=1.0, cost_giou=1.0)
    pred = torch.tensor([[0.0, 0.0, 1.0, 1.0], [10.0, 10.0, 11.0, 11.0]])
    tgt = torch.tensor([[10.1, 10.0, 11.0, 11.0], [0.0, 0.0, 1.1, 1.0]])

    row_ind, col_ind = matcher(pred, tgt)

    assert row_ind.tolist() == [0, 1]
    assert col_ind.tolist() == [1, 0]


def test_matcher_handles_empty_targets():
    matcher = HungarianMatcher()
    pred = torch.zeros((4, 4))

    row_ind, col_ind = matcher(pred, torch.empty((0, 4)))

    assert row_ind.numel() == 0
    assert col_ind.numel() == 0
    assert row_ind.dtype == torch.long
    assert col_ind.dtype == torch.long
    assert row_ind.device == pred.device
