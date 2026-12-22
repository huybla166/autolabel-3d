"""Gói COCO giao cho khách: chỉ định dạng COCO chuẩn + ảnh đã làm mờ, toạ độ khớp ảnh gốc của người dùng.

Bản xuất nội bộ (exporter.export_dataset) có thêm manifest, labels.jsonl, correction log, qa_report.md để truy vết
nguồn gốc nhãn. Khách cần một file COCO mở được bằng công cụ thường (pycocotools, CVAT, Roboflow, Ultralytics...) cùng ảnh:

    annotations.json   info / licenses / images / annotations / categories (trường chuẩn của COCO)
    images/<tên>.jpg   ảnh đã làm mờ mặt + biển số (không bao giờ gửi ảnh gốc)

Tên ảnh: bộ ảnh tải lên giữ tên file gốc; video: <tên video>_<số frame>.jpg; nuScenes / KITTI: tên file camera gốc.
Bộ ảnh khác cỡ: lúc nhận dữ liệu ảnh được co vào khung của ảnh đầu (viền đen); ở đây box, polygon và ảnh được trả về
đúng cỡ, toạ độ của ảnh gốc.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from PIL import Image

from src.services.pipeline import image_path
from src.services.privacy import PrivacyError, anonymized_path

ANN_KEYS = ("id", "image_id", "category_id", "bbox", "area", "iscrowd", "segmentation")


def _source(store, frame, videos: dict) -> tuple[str, list[int] | None, list[float] | None]:
    """(tên file cho người dùng, cỡ gốc [w, h] hoặc None, fit [scale, x0, y0] hoặc None) của ảnh keyframe."""
    vid = frame.scene
    if vid.startswith("vid-"):
        if vid not in videos:
            videos[vid] = store.load_video(vid)
        v = videos[vid]
        if v is not None:
            for k, e in enumerate(v.timeline):
                if e.sample_token == frame.sample_token:
                    if e.src_name:
                        return e.src_name, e.src_size, e.fit
                    stem = Path(v.name).stem if v.source == "upload" else frame.frame_id
                    return f"{stem}_{k:05d}.jpg", None, None
    return Path(str(frame.image.path if getattr(frame, "image", None) else frame.frame_id)).name, None, None


def _unfit_box(b: list[float], fit, size) -> list[float]:
    s, x0, y0 = fit
    x1, y1 = (b[0] - x0) / s, (b[1] - y0) / s
    x2, y2 = (b[0] + b[2] - x0) / s, (b[1] + b[3] - y0) / s
    w, h = size
    x1, x2 = max(0.0, min(w, x1)), max(0.0, min(w, x2))
    y1, y2 = max(0.0, min(h, y1)), max(0.0, min(h, y2))
    return [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]


def _unfit_seg(seg, fit):
    if not isinstance(seg, list):
        return seg
    s, x0, y0 = fit
    return [[round((v - (x0 if i % 2 == 0 else y0)) / s, 2) for i, v in enumerate(poly)] for poly in seg]


def build_client_zip(src_dir: Path, store, dataroot, privacy_cfg, out_zip: Path, fmt: str = "coco") -> dict:
    """fmt: coco / yolo / yolo_seg / voc / cvat (src/services/export_formats.py): cùng ảnh, khác file nhãn."""
    from src.services.export_formats import image_dir, label_files

    coco = json.loads((Path(src_dir) / "coco.json").read_text(encoding="utf-8"))
    img_dir = image_dir(fmt)
    images, missing, kept, used, videos = [], 0, {}, set(), {}
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_name(out_zip.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for im in coco["images"]:
            fid = im.get("frame_id")
            try:
                frame = store.load_frame(fid)
                name, size, fit = _source(store, frame, videos)
                src = anonymized_path(store.root, image_path(dataroot, frame, 0, workspace=store.root), privacy_cfg)
            except (PrivacyError, FileNotFoundError, KeyError, ValueError, AttributeError):
                missing += 1  # chưa có ảnh đã làm mờ: bỏ ảnh đó (không bao giờ chép ảnh gốc)
                continue
            stem = Path(name).stem  # ảnh đã làm mờ luôn là JPEG: đuôi .jpg cho khớp nội dung
            name, n = f"{stem}.jpg", 2
            while name.lower() in used:  # hai ảnh cùng tên (ở hai thư mục khác nhau trong file nén)
                name, n = f"{stem}_{n}.jpg", n + 1
            used.add(name.lower())
            width, height = im["width"], im["height"]
            if size and fit and (fit[0] != 1.0 or fit[1] or fit[2] or list(size) != [width, height]):
                # ảnh đã bị co vào khung chung: cắt bỏ viền rồi đưa về đúng cỡ gốc
                s, x0, y0 = fit
                with Image.open(src) as img:
                    crop = img.convert("RGB").crop((int(x0), int(y0), int(x0) + round(size[0] * s), int(y0) + round(size[1] * s)))
                    buf = io.BytesIO()
                    crop.resize(tuple(size), Image.BICUBIC).save(buf, "JPEG", quality=92)
                z.writestr(f"{img_dir}/{name}", buf.getvalue(), compress_type=zipfile.ZIP_STORED)
                width, height = size
            else:
                fit = None
                z.write(src, f"{img_dir}/{name}", compress_type=zipfile.ZIP_STORED)
            kept[im["id"]] = (fit, [width, height])
            images.append({"id": im["id"], "file_name": name, "width": width, "height": height})
        anns = []
        for a in coco["annotations"]:
            if a["image_id"] not in kept:
                continue
            out = {k: a[k] for k in ANN_KEYS if k in a}
            fit, size = kept[a["image_id"]]
            if fit:
                out["bbox"] = _unfit_box(a["bbox"], fit, size)
                out["area"] = round(out["bbox"][2] * out["bbox"][3], 2)
                out["segmentation"] = _unfit_seg(a.get("segmentation", []), fit)
            anns.append(out)
        cats = [{"id": c["id"], "name": c["name"], "supercategory": c.get("supercategory", "object")}
                for c in coco["categories"]]  # fmt: skip
        out = {"info": {"description": "AutoLabel 3D", "version": "1.0"}, "licenses": [],
               "images": images, "annotations": anns, "categories": cats}  # fmt: skip
        for path, text in label_files(fmt, out).items():
            z.writestr(path, text)
    tmp.replace(out_zip)
    return {"frames": len(images), "objects": len(anns), "images_missing": missing}
