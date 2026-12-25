import pytest
import torch
from PIL import Image

from gdino_loss import (
    GroundingDINOLoss,
    SimpleGroundingLoss,
    build_targets,
    cxcywh_to_xyxy_pixels,
)
from matcher import HungarianMatcher


def test_cxcywh_to_xyxy_pixels_converts_normalized_boxes():
    pred = torch.tensor([[0.5, 0.5, 0.2, 0.4]])
    size = torch.tensor([100.0, 200.0])

    boxes = cxcywh_to_xyxy_pixels(pred, size)

    assert torch.allclose(boxes, torch.tensor([[40.0, 60.0, 60.0, 140.0]]), atol=1e-4)


def test_build_targets_handles_pil_and_tensor_images():
    batch = {
        "images": [Image.new("RGB", (100, 80)), torch.zeros(3, 64, 128)],
        "boxes": [torch.tensor([[0.0, 0.0, 10.0, 10.0]]), torch.empty((0, 4))],
    }

    targets = build_targets(batch, device="cpu")

    assert targets[0]["size"].tolist() == [100.0, 80.0]
    assert targets[0]["boxes"].dtype == torch.float32
    assert targets[1]["size"].tolist() == [128.0, 64.0]
    assert targets[1]["boxes"].shape == (0, 4)


def test_build_targets_requires_matching_image():
    batch = {"images": [], "boxes": [torch.zeros((1, 4))]}
    with pytest.raises(ValueError, match="matching image"):
        build_targets(batch, device="cpu")


def test_grounding_loss_is_small_for_perfect_prediction():
    loss_fn = GroundingDINOLoss(HungarianMatcher())
    outputs = [
        {
            # Normalized cxcywh -> [25, 25, 75, 75] on a 100x100 image.
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.5, 0.5]], [[0.5, 0.5, 0.5, 0.5]]]),
            "logits": torch.tensor(
                [[[10.0, 10.0, 10.0, 10.0], [-10.0, -10.0, -10.0, -10.0]]]
            ),
        }
    ]
    targets = [
        {
            "boxes": torch.tensor([[25.0, 25.0, 75.0, 75.0]]),
            "size": torch.tensor([100.0, 100.0]),
        }
    ]

    loss = loss_fn(outputs, targets)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() < 0.01


def test_grounding_loss_requires_image_size_and_tolerates_empty_targets():
    loss_fn = GroundingDINOLoss(HungarianMatcher())
    outputs = [
        {
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
            "logits": torch.zeros(1, 2, 3),
        }
    ]

    assert loss_fn(outputs, [{"boxes": torch.empty((0, 4))}]).item() == 0.0
    with pytest.raises(ValueError, match="image 'size'"):
        loss_fn(outputs, [{"boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]])}])


def test_grounding_loss_backpropagates_finite_gradients():
    torch.manual_seed(0)
    pred_boxes = torch.tensor(
        [[[0.5, 0.5, 0.4, 0.4]]], requires_grad=True
    )
    logits = torch.randn(1, 2, 3, requires_grad=True)
    loss_fn = GroundingDINOLoss(HungarianMatcher())

    loss = loss_fn(
        [{"pred_boxes": pred_boxes, "logits": logits}],
        [
            {
                "boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
                "size": torch.tensor([100.0, 100.0]),
            }
        ],
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert pred_boxes.grad is not None and torch.isfinite(pred_boxes.grad).all()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_grounding_loss_handles_empty_inputs():
    loss_fn = GroundingDINOLoss(HungarianMatcher())
    assert loss_fn([], []).item() == 0.0


def test_simple_grounding_loss_handles_empty_inputs():
    loss_fn = SimpleGroundingLoss()
    assert loss_fn([], []).item() == 0.0


def test_simple_grounding_loss_computes_finite_value():
    loss_fn = SimpleGroundingLoss()
    outputs = [{"logits": torch.zeros(1, 3, 4)}]
    targets = [{"boxes": torch.zeros((2, 4))}]

    loss = loss_fn(outputs, targets)

    assert torch.isfinite(loss)
    assert loss.item() > 0
