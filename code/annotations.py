"""Parser for the dataset's polygon-level XML annotations."""

import xml.etree.ElementTree as ET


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
