"""Định dạng nhãn 2D cho gói xuất của khách, dựng từ cùng dữ liệu COCO chuẩn (export_coco_client.build_client_zip).

    coco      annotations.json                                   ảnh: images/
    yolo      labels/<ảnh>.txt  "lớp cx cy w h" (chuẩn hoá 0–1), data.yaml, classes.txt     ảnh: images/
    yolo_seg  như yolo nhưng mỗi dòng là polygon "lớp x1 y1 x2 y2 …" (box không có mask: 4 góc box)
    voc       Annotations/<ảnh>.xml (Pascal VOC), ImageSets/Main/default.txt              ảnh: JPEGImages/
    cvat      annotations.xml (CVAT for images 1.1: <polygon> khi có mask, không thì <box>) ảnh: images/

Toạ độ đầu vào: COCO đã trả về đúng cỡ ảnh gốc (bbox [x, y, w, h], segmentation [[x1, y1, …], …]).
"""

from __future__ import annotations

import json
from xml.sax.saxutils import escape

FORMATS = {
    "coco": "COCO",
    "yolo": "YOLO",
    "yolo_seg": "YOLO segmentation",
    "voc": "Pascal VOC",
    "cvat": "CVAT XML",
}


QUOTE = {'"': "&quot;"}


def image_dir(fmt: str) -> str:
    return "JPEGImages" if fmt == "voc" else "images"


def _stem(name: str) -> str:
    return name.rsplit(".", 1)[0]


def _polys(a: dict) -> list[list[float]]:
    seg = a.get("segmentation")
    if isinstance(seg, list):
        return [p for p in seg if isinstance(p, list) and len(p) >= 6]
    return []


def _clip(v: float) -> float:
    return min(1.0, max(0.0, v))


def _yolo(coco: dict, seg: bool) -> dict[str, str]:
    cats = coco["categories"]
    idx = {c["id"]: i for i, c in enumerate(cats)}
    by_img: dict[int, list[str]] = {im["id"]: [] for im in coco["images"]}
    sizes = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    for a in coco["annotations"]:
        if a["image_id"] not in sizes or a["category_id"] not in idx:
            continue
        w, h = sizes[a["image_id"]]
        x, y, bw, bh = a["bbox"]
        k = idx[a["category_id"]]
        if seg:
            polys = _polys(a) or [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]
            for p in polys:
                pts = " ".join(f"{_clip(v / (w if i % 2 == 0 else h)):.6f}" for i, v in enumerate(p))
                by_img[a["image_id"]].append(f"{k} {pts}")
        else:
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            by_img[a["image_id"]].append(f"{k} {_clip(cx):.6f} {_clip(cy):.6f} {_clip(bw / w):.6f} {_clip(bh / h):.6f}")
    files = {f"labels/{_stem(im['file_name'])}.txt": "\n".join(by_img[im["id"]]) + ("\n" if by_img[im["id"]] else "")
             for im in coco["images"]}  # fmt: skip
    names = [c["name"] for c in cats]
    files["classes.txt"] = "\n".join(names) + "\n"
    files["data.yaml"] = "\n".join(
        ["# Ultralytics YOLO: yolo train data=data.yaml", "path: .", "train: images", "val: images",
         f"nc: {len(names)}", "names:"] + [f"  {i}: {json.dumps(n, ensure_ascii=False)}" for i, n in enumerate(names)]
    ) + "\n"  # fmt: skip
    return files


def _voc(coco: dict) -> dict[str, str]:
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    by_img: dict[int, list[dict]] = {im["id"]: [] for im in coco["images"]}
    for a in coco["annotations"]:
        if a["image_id"] in by_img and a["category_id"] in cats:
            by_img[a["image_id"]].append(a)
    files = {}
    for im in coco["images"]:
        objs = []
        for a in by_img[im["id"]]:
            x, y, w, h = a["bbox"]
            objs.append(
                "  <object>\n"
                f"    <name>{escape(cats[a['category_id']])}</name>\n"
                "    <pose>Unspecified</pose>\n    <truncated>0</truncated>\n    <difficult>0</difficult>\n"
                "    <bndbox>\n"
                f"      <xmin>{round(x)}</xmin>\n      <ymin>{round(y)}</ymin>\n"
                f"      <xmax>{round(x + w)}</xmax>\n      <ymax>{round(y + h)}</ymax>\n"
                "    </bndbox>\n  </object>\n"
            )
        files[f"Annotations/{_stem(im['file_name'])}.xml"] = (
            "<annotation>\n"
            "  <folder>JPEGImages</folder>\n"
            f"  <filename>{escape(im['file_name'])}</filename>\n"
            "  <source><database>AutoLabel 3D</database></source>\n"
            f"  <size>\n    <width>{im['width']}</width>\n    <height>{im['height']}</height>\n    <depth>3</depth>\n  </size>\n"
            "  <segmented>0</segmented>\n" + "".join(objs) + "</annotation>\n"
        )
    files["ImageSets/Main/default.txt"] = "\n".join(_stem(im["file_name"]) for im in coco["images"]) + "\n"
    files["labels.txt"] = "\n".join(c["name"] for c in coco["categories"]) + "\n"
    return files


def _cvat(coco: dict) -> dict[str, str]:
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    by_img: dict[int, list[dict]] = {im["id"]: [] for im in coco["images"]}
    for a in coco["annotations"]:
        if a["image_id"] in by_img and a["category_id"] in cats:
            by_img[a["image_id"]].append(a)
    labels = "".join(f"        <label><name>{escape(n)}</name><type>any</type><attributes></attributes></label>\n"
                     for n in cats.values())  # fmt: skip
    out = [
        '<?xml version="1.0" encoding="utf-8"?>\n<annotations>\n  <version>1.1</version>\n  <meta>\n    <task>\n',
        "      <name>AutoLabel 3D</name>\n      <mode>annotation</mode>\n",
        f"      <size>{len(coco['images'])}</size>\n      <labels>\n{labels}      </labels>\n    </task>\n  </meta>\n",
    ]
    for i, im in enumerate(coco["images"]):
        fname = escape(im["file_name"], QUOTE)
        out.append(f'  <image id="{i}" name="{fname}" width="{im["width"]}" height="{im["height"]}">\n')
        for a in by_img[im["id"]]:
            name = escape(cats[a["category_id"]], QUOTE)
            x, y, w, h = a["bbox"]
            polys = _polys(a)
            for p in polys:  # có mask: polygon (CVAT tự suy ra box), không thêm box trùng
                pts = ";".join(f"{p[j]:.2f},{p[j + 1]:.2f}" for j in range(0, len(p) - 1, 2))
                out.append(f'    <polygon label="{name}" source="auto" occluded="0" points="{pts}" z_order="0"></polygon>\n')
            if not polys:
                out.append(f'    <box label="{name}" source="auto" occluded="0" xtl="{x:.2f}" ytl="{y:.2f}" '
                           f'xbr="{x + w:.2f}" ybr="{y + h:.2f}" z_order="0"></box>\n')  # fmt: skip
        out.append("  </image>\n")
    out.append("</annotations>\n")
    return {"annotations.xml": "".join(out)}


def label_files(fmt: str, coco: dict) -> dict[str, str]:
    """{đường dẫn trong file zip: nội dung} của phần nhãn cho một định dạng."""
    if fmt == "coco":
        return {"annotations.json": json.dumps(coco, ensure_ascii=False)}
    if fmt in ("yolo", "yolo_seg"):
        return _yolo(coco, seg=fmt == "yolo_seg")
    if fmt == "voc":
        return _voc(coco)
    if fmt == "cvat":
        return _cvat(coco)
    raise ValueError(f"Định dạng không hỗ trợ: {fmt}")
