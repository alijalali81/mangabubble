import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import sys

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

            boxes.append({
                "id": ono.attrib["id"],
                "text": ono.text,
                "polygon": poly
            })

        pages.append({
            "index": page_index,
            "width": width,
            "height": height,
            "boxes": boxes
        })

    return pages

def draw_page(image_path, page_data):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    for box in page_data["boxes"]:
        poly = box["polygon"]
        draw.polygon(poly, outline=(255, 0, 0, 255), width=4)
        # optional: draw label
        x0, y0 = poly[0]
        draw.text((x0, y0), box["text"], fill=(255, 0, 0, 255))

    plt.figure(figsize=(10, 10))
    plt.imshow(img)
    plt.axis("off")
    plt.show()


def get_project_root():
    # Case 1: running as a script → __file__ exists
    if "__file__" in globals():
        return Path(__file__).resolve().parent.parent
    
    # Case 2: running in Jupyter / IPython → use current working directory
    return Path.cwd().parent

ROOT = get_project_root()

data_root = ROOT / "data"
xml_path = data_root / "annotations" / "RisingGirl.xml"
img_dir = data_root /"images" / "RisingGirl"

pages = parse_annotation(xml_path)
    
# pick a page that has boxes, e.g. page index 3
page_idx = 3
page_data = next(p for p in pages if p["index"] == page_idx)

image_path = img_dir / f"{page_idx:03d}.jpg"

draw_page(image_path, page_data)