"""Visualise polygon annotations on a manga page."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


def parse_annotation(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    pages = []
    for page in root.find("pages").findall("page"):
        page_index = int(page.attrib["index"])
        width = int(page.attrib["width"])
        height = int(page.attrib["height"])

        boxes = []
        for ono in page.findall("onomatopoeia"):
            poly = []
            # coordinates are x0,y0 ... xN,yN
            for k, v in ono.attrib.items():
                if k.startswith("x"):
                    idx = k[1:]
                    x = int(v)
                    y = int(ono.attrib[f"y{idx}"])
                    poly.append((x, y))

            boxes.append(
                {
                    "id": ono.attrib["id"],
                    "text": ono.text,
                    "polygon": poly,
                }
            )

        pages.append(
            {
                "index": page_index,
                "width": width,
                "height": height,
                "boxes": boxes,
            }
        )

    return pages


def get_project_root():
    # Case 1: running as a script -> __file__ exists
    if "__file__" in globals():
        return Path(__file__).resolve().parent.parent

    # Case 2: running in Jupyter / IPython -> use current working directory
    return Path.cwd().parent


def draw_page(image_path, page_data, show=True):
    """Draw annotated polygons and optionally display the result."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    for box in page_data["boxes"]:
        poly = box["polygon"]
        if len(poly) < 2:
            continue
        draw.polygon(poly, outline=(255, 0, 0, 255), width=4)
        x0, y0 = poly[0]
        draw.text((x0, y0), box["text"] or "", fill=(255, 0, 0, 255))

    if show:
        plt.figure(figsize=(10, 10))
        plt.imshow(img)
        plt.axis("off")
        plt.show()

    return img


def parse_args(argv=None):
    root = get_project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=root / "data")
    parser.add_argument("--page-index", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the annotated page instead of only showing it.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    xml_path = args.data_root / "annotations" / "RisingGirl.xml"
    img_dir = args.data_root / "images" / "RisingGirl"

    pages = parse_annotation(xml_path)
    page_data = next(
        (p for p in pages if p["index"] == args.page_index), None
    )
    if page_data is None:
        raise SystemExit(f"Page {args.page_index} not found in {xml_path}")

    image_path = img_dir / f"{args.page_index:03d}.jpg"
    if not image_path.exists():
        raise SystemExit(
            f"Missing image {image_path}. Place the licensed dataset under "
            f"{args.data_root} before running this script."
        )

    img = draw_page(image_path, page_data, show=args.output is None)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        img.save(args.output)
        print(f"Saved annotated page to {args.output}")


if __name__ == "__main__":
    main()
