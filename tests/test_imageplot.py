from PIL import Image

import imageplot


def _sample_xml(path):
    path.write_text(
        """<book><pages>
  <page index="3" width="20" height="10">
    <onomatopoeia id="a" x0="1" y0="1" x1="10" y1="1" x2="10" y2="8">ドン</onomatopoeia>
  </page>
</pages></book>""",
        encoding="utf-8",
    )
    return path


def test_import_has_no_side_effects_or_required_data():
    assert imageplot.get_project_root().name != "code"
    assert (imageplot.get_project_root() / "code").is_dir()


def test_parse_annotation_and_draw_page(tmp_path):
    xml_path = _sample_xml(tmp_path / "sample.xml")
    pages = imageplot.parse_annotation(xml_path)

    assert pages[0]["index"] == 3
    assert pages[0]["boxes"][0]["text"] == "ドン"
    assert pages[0]["boxes"][0]["polygon"] == [(1, 1), (10, 1), (10, 8)]

    image_path = tmp_path / "003.jpg"
    Image.new("RGB", (20, 10), color=(255, 255, 255)).save(image_path)

    annotated = imageplot.draw_page(image_path, pages[0], show=False)

    assert annotated.size == (20, 10)
    assert annotated.mode == "RGB"


def test_main_saves_annotated_page(tmp_path):
    data_root = tmp_path / "data"
    (data_root / "annotations").mkdir(parents=True)
    (data_root / "images" / "RisingGirl").mkdir(parents=True)
    _sample_xml(data_root / "annotations" / "RisingGirl.xml")
    Image.new("RGB", (20, 10), color=(255, 255, 255)).save(
        data_root / "images" / "RisingGirl" / "003.jpg"
    )
    output = tmp_path / "out.png"

    imageplot.main(
        ["--data-root", str(data_root), "--page-index", "3", "--output", str(output)]
    )

    assert output.exists()
    assert Image.open(output).size == (20, 10)
