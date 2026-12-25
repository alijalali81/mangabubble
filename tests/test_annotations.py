from annotations import parse_annotation


def test_parse_annotation_reads_pages_and_polygons(tmp_path):
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(
        """<?xml version='1.0' encoding='utf-8'?>
<book title="sample">
  <pages>
    <page height="120" index="0" width="200" />
    <page height="300" index="1" width="400">
      <onomatopoeia id="a1" x0="10" y0="20" x1="50" y1="20" x2="50" y2="60">ドン!</onomatopoeia>
      <onomatopoeia id="a2" x0="1" y0="2" x1="3" y1="4">バタ</onomatopoeia>
    </page>
  </pages>
</book>
""",
        encoding="utf-8",
    )

    pages = parse_annotation(xml_path)

    assert pages == [
        {
            "index": 0,
            "width": 200,
            "height": 120,
            "boxes": [],
        },
        {
            "index": 1,
            "width": 400,
            "height": 300,
            "boxes": [
                {
                    "id": "a1",
                    "text": "ドン!",
                    "polygon": [(10, 20), (50, 20), (50, 60)],
                },
                {
                    "id": "a2",
                    "text": "バタ",
                    "polygon": [(1, 2), (3, 4)],
                },
            ],
        },
    ]


def test_parse_annotation_accepts_string_path(tmp_path):
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(
        "<book><pages><page index='7' width='10' height='20'/></pages></book>",
        encoding="utf-8",
    )

    pages = parse_annotation(str(xml_path))

    assert pages[0]["index"] == 7
    assert pages[0]["width"] == 10
    assert pages[0]["height"] == 20
