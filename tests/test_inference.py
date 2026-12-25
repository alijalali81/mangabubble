import torch
from PIL import Image

import gdino_inference
import gdino_utils
from gdino_wrapper import GroundingDINOWrapper


def test_draw_predictions_returns_annotated_copy():
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))
    results = {
        "scores": torch.tensor([0.9]),
        "boxes": torch.tensor([[2.0, 3.0, 12.0, 14.0]]),
    }

    out = gdino_inference.draw_predictions(image.copy(), results)

    assert out.size == (32, 32)
    assert out.mode == "RGB"
    assert list(out.getdata()) != list(image.getdata())


def test_postprocess_uses_processor_with_original_size():
    class DummyProcessor:
        def post_process_grounded_object_detection(
            self, outputs, threshold, target_sizes
        ):
            assert torch.equal(outputs["logits"], torch.zeros(1, 2, 3))
            assert threshold == 0.05
            assert target_sizes.tolist() == [[100, 200]]
            return [{"scores": torch.tensor([0.5]), "boxes": torch.tensor([[1, 2, 3, 4]])}]

    results = gdino_inference.postprocess(
        {"logits": torch.zeros(1, 2, 3)},
        DummyProcessor(),
        orig_size=(100, 200),
        box_threshold=0.05,
    )

    assert results["boxes"].tolist() == [[1, 2, 3, 4]]


def test_wrapper_prepare_inputs_keeps_pil_images_and_moves_boxes():
    class DummyModel(torch.nn.Module):
        pass

    wrapper = GroundingDINOWrapper(DummyModel(), object(), device="cpu")
    image = Image.new("RGB", (8, 8))
    batch = {
        "images": [image],
        "prompts": ["onomatopoeia"],
        "boxes": [torch.zeros((1, 4))],
        "page_indices": [0],
    }

    prepared = wrapper.prepare_inputs(batch)

    assert prepared["images"][0] is image
    assert prepared["captions"] == ["onomatopoeia"]
    assert prepared["boxes"][0].device.type == "cpu"


def test_build_gdino_input_handles_pil_and_tensors():
    image = Image.new("RGB", (8, 8))
    sample = {
        "images": [image, torch.zeros(3, 8, 8)],
        "boxes": [torch.zeros((1, 4))],
        "prompts": ["p"],
        "page_indices": [0],
    }

    prepared = gdino_utils.build_gdino_input(sample, device="cpu")

    assert prepared["images"][0] is image
    assert prepared["images"][1].device.type == "cpu"
    assert prepared["captions"] == ["p"]
