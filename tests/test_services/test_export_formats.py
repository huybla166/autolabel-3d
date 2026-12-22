"""Định dạng xuất 2D dựng từ COCO chuẩn: YOLO, YOLO segmentation, Pascal VOC, CVAT XML."""

import xml.etree.ElementTree as ET

import pytest

from src.services.export_formats import FORMATS, image_dir, label_files

COCO = {
    "images": [{"id": 1, "file_name": "cam_01.jpg", "width": 200, "height": 100},
               {"id": 2, "file_name": "trống.jpg", "width": 50, "height": 50}],
    "annotations": [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [20, 10, 40, 20], "area": 800, "iscrowd": 0,
         "segmentation": [[20, 10, 60, 10, 60, 30, 20, 30]]},
        {"id": 2, "image_id": 1, "category_id": 7, "bbox": [100, 50, 50, 50], "area": 2500, "iscrowd": 0, "segmentation": []},
    ],
    "categories": [{"id": 3, "name": "car"}, {"id": 7, "name": "traffic cone"}],
}  # fmt: skip


def test_yolo_boxes_normalized_and_class_index():
    f = label_files("yolo", COCO)
    assert f["labels/cam_01.txt"].splitlines() == ["0 0.200000 0.200000 0.200000 0.200000",
                                                    "1 0.625000 0.750000 0.250000 0.500000"]  # fmt: skip
    assert f["labels/trống.txt"] == ""  # ảnh không có vật vẫn có file nhãn rỗng
    assert f["classes.txt"] == "car\ntraffic cone\n"
    assert '0: "car"' in f["data.yaml"] and "nc: 2" in f["data.yaml"]


def test_yolo_seg_uses_mask_or_box_corners():
    rows = label_files("yolo_seg", COCO)["labels/cam_01.txt"].splitlines()
    assert rows[0].split()[0] == "0" and len(rows[0].split()) == 9
    assert rows[1] == "1 0.500000 0.500000 0.750000 0.500000 0.750000 1.000000 0.500000 1.000000"


def test_voc_xml():
    f = label_files("voc", COCO)
    root = ET.fromstring(f["Annotations/cam_01.xml"])
    assert root.findtext("filename") == "cam_01.jpg" and root.findtext("size/width") == "200"
    objs = root.findall("object")
    assert [o.findtext("name") for o in objs] == ["car", "traffic cone"]
    assert [objs[1].findtext(f"bndbox/{k}") for k in ("xmin", "ymin", "xmax", "ymax")] == ["100", "50", "150", "100"]
    assert f["ImageSets/Main/default.txt"].split() == ["cam_01", "trống"]
    assert image_dir("voc") == "JPEGImages" and image_dir("yolo") == "images"


def test_cvat_xml_polygon_when_mask_else_box():
    root = ET.fromstring(label_files("cvat", COCO)["annotations.xml"].encode())
    assert [lb.findtext("name") for lb in root.findall("meta/task/labels/label")] == ["car", "traffic cone"]
    im = root.find("image[@name='cam_01.jpg']")
    assert im.get("width") == "200"
    poly = im.findall("polygon")
    box = im.findall("box")
    assert len(poly) == 1 and poly[0].get("label") == "car" and poly[0].get("points").startswith("20.00,10.00;")
    assert len(box) == 1 and box[0].get("label") == "traffic cone" and box[0].get("xbr") == "150.00"


def test_unknown_format():
    assert set(FORMATS) == {"coco", "yolo", "yolo_seg", "voc", "cvat"}
    with pytest.raises(ValueError):
        label_files("xml", COCO)
