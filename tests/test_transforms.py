import random

import torch
from PIL import Image

import transforms as transforms_module
from transforms import DetectionTransforms


def test_resize_scales_boxes_and_polygons_without_flipping():
    image = Image.new("RGB", (200, 100), color=(12, 34, 56))
    boxes = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
    polygons = [[(10, 20), (50, 20), (50, 60), (10, 60)]]

    transform = DetectionTransforms(resize=(800, 800), augment=False)
    out_img, out_boxes, out_polygons = transform(image, boxes, polygons)

    assert isinstance(out_img, Image.Image)
    assert out_img.size == (800, 800)
    assert out_boxes.tolist() == [[40.0, 160.0, 200.0, 480.0]]
    assert out_polygons == [[(40, 160), (200, 160), (200, 480), (40, 480)]]


def test_horizontal_flip_updates_boxes_and_polygons(monkeypatch):
    monkeypatch.setattr(transforms_module.random, "random", lambda: 0.0)
    image = Image.new("RGB", (200, 100), color=(12, 34, 56))
    boxes = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
    polygons = [[(10, 20), (50, 20), (50, 60), (10, 60)]]

    transform = DetectionTransforms(resize=(800, 800), augment=True)
    out_img, out_boxes, out_polygons = transform(image, boxes, polygons)

    assert isinstance(out_img, Image.Image)
    assert out_boxes.tolist() == [[600.0, 160.0, 760.0, 480.0]]
    assert out_polygons == [[(760, 160), (600, 160), (600, 480), (760, 480)]]


def test_no_flip_when_random_draw_is_high(monkeypatch):
    monkeypatch.setattr(transforms_module.random, "random", lambda: 0.99)
    image = Image.new("RGB", (100, 100))
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    polygons = [[(0, 0), (10, 0), (10, 10)]]

    transform = DetectionTransforms(resize=(100, 100), augment=True)
    _, out_boxes, _ = transform(image, boxes, polygons)

    assert out_boxes.tolist() == [[0.0, 0.0, 10.0, 10.0]]
    assert random.random() == 0.99
