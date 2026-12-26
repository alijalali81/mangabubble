import pytest
import torch
from PIL import Image

from mangadataloader import (
    MangaOnomatopoeiaDataset,
    build_text_prompt,
    detection_collate_fn,
    polygon_to_bbox,
)


def _page(index, boxes):
    return {"index": index, "width": 100, "height": 80, "boxes": boxes}


def _box(text, polygon):
    return {"id": f"id-{text}", "text": text, "polygon": polygon}


def _save_image(path, size=(100, 80)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(255, 255, 255)).save(path)


def test_polygon_to_bbox():
    poly = [(10, 40), (30, 20), (50, 60)]
    assert polygon_to_bbox(poly) == [10, 20, 50, 60]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("category", "onomatopoeia"),
        ("generic", "onomatopoeia. sound effect"),
        ("japanese", "オノマトペ. 効果音"),
    ],
)
def test_build_text_prompt_modes(mode, expected):
    prompt = build_text_prompt(mode=mode)
    assert prompt == expected
    assert "ドン" not in prompt
    assert "バタ" not in prompt


def test_build_text_prompt_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown prompt mode"):
        build_text_prompt(mode="unknown")


def test_build_text_prompt_rejects_removed_oracle_modes():
    with pytest.raises(ValueError, match="Unknown prompt mode"):
        build_text_prompt(mode="hybrid")

    with pytest.raises(ValueError, match="Unknown prompt mode"):
        build_text_prompt(mode="japanese-label-list")


@pytest.mark.parametrize(
    "mode", ["category", "generic", "japanese"]
)
def test_dataset_prompts_are_label_free(tmp_path, mode):
    img_dir = tmp_path / "images"
    _save_image(img_dir / "000.jpg")
    labels = ["UNIQUE_SFX_LABEL", "unique-sfx-label-2"]
    pages = [
        _page(
            0,
            [
                _box(labels[0], [(10, 20), (50, 20), (50, 60), (10, 60)]),
                _box(labels[1], [(1, 1), (9, 1), (9, 9)]),
            ],
        )
    ]

    dataset = MangaOnomatopoeiaDataset(pages, img_dir, prompt_mode=mode)
    sample = dataset[0]

    assert sample["prompt"] == build_text_prompt(mode=mode)
    for label in labels:
        assert label not in sample["prompt"]
    # Ground-truth labels remain available as metadata, just not as prompts.
    assert sample["labels"] == labels


def test_dataset_filters_empty_and_missing_pages(tmp_path):
    img_dir = tmp_path / "images"
    _save_image(img_dir / "000.jpg")

    pages = [
        _page(0, [_box("ドン", [(10, 20), (50, 20), (50, 60), (10, 60)])]),
        _page(1, []),
        _page(
            2,
            [_box("missing", [(0, 0), (10, 0), (10, 10)])],
        ),
    ]

    dataset = MangaOnomatopoeiaDataset(pages, img_dir, prompt_mode="generic")

    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["page_index"] == 0
    assert sample["labels"] == ["ドン"]
    assert sample["prompt"] == "onomatopoeia. sound effect"
    assert "ドン" not in sample["prompt"]
    assert isinstance(sample["image"], Image.Image)
    assert sample["boxes"].tolist() == [[10.0, 20.0, 50.0, 60.0]]
    assert sample["polygons"] == [[(10, 20), (50, 20), (50, 60), (10, 60)]]


def test_dataset_skips_malformed_polygons(tmp_path):
    img_dir = tmp_path / "images"
    _save_image(img_dir / "000.jpg")
    pages = [
        _page(
            0,
            [
                _box("bad", [(1, 1), (2, 2)]),
                _box("good", [(5, 5), (20, 5), (20, 20)]),
            ],
        )
    ]

    dataset = MangaOnomatopoeiaDataset(pages, img_dir, prompt_mode="japanese")
    sample = dataset[0]

    assert sample["labels"] == ["good"]
    assert sample["boxes"].tolist() == [[5.0, 5.0, 20.0, 20.0]]
    assert sample["prompt"] == "オノマトペ. 効果音"
    assert "good" not in sample["prompt"]


def test_dataset_applies_transform(tmp_path):
    img_dir = tmp_path / "images"
    _save_image(img_dir / "000.jpg", size=(50, 40))
    pages = [
        _page(0, [_box("x", [(0, 0), (10, 0), (10, 20), (0, 20)])]),
    ]

    def transform(img, boxes, polygons):
        return img.resize((100, 80)), boxes * 2, polygons

    dataset = MangaOnomatopoeiaDataset(pages, img_dir, transform=transform)
    sample = dataset[0]

    assert sample["image"].size == (100, 80)
    assert sample["boxes"].tolist() == [[0.0, 0.0, 20.0, 40.0]]
    assert sample["polygons"] == [[(0, 0), (10, 0), (10, 20), (0, 20)]]
    assert torch.isfinite(sample["boxes"]).all()


def test_detection_collate_fn_preserves_lists():
    samples = [
        {
            "image": Image.new("RGB", (10, 10)),
            "boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            "labels": ["a"],
            "polygons": [[(0, 0), (1, 1), (1, 0)]],
            "page_index": 0,
            "prompt": "a",
        },
        {
            "image": Image.new("RGB", (20, 20)),
            "boxes": torch.empty((0, 4)),
            "labels": [],
            "polygons": [],
            "page_index": 3,
            "prompt": "",
        },
    ]

    batch = detection_collate_fn(samples)

    assert len(batch["images"]) == 2
    assert batch["page_indices"] == [0, 3]
    assert batch["prompts"] == ["a", ""]
    assert batch["boxes"][1].shape == (0, 4)
    assert batch["labels"][0] == ["a"]
