"""nuImages YOLO -> COCO json cho bộ train của SAM 3 (Meta). Tên lớp = cụm từ prompt.

    python make_coco.py --list weak-r3.txt --out coco_weak --limit 8000 [--remap D:=E:]
    python make_coco.py --val E:/Data/nuimages_yolo/images/val --out coco_val --limit 1000 --seed 0
Ảnh nuImages đều 1600x900. Ghi <out>/_annotations.coco.json; file_name = tên file (img_folder = thư mục ảnh).
"""
import argparse
import json
import random
from pathlib import Path

NAMES = ["car", "truck", "bus", "trailer", "construction vehicle", "pedestrian", "bicycle", "motorcycle",
         "traffic cone", "barrier"]  # fmt: skip
W, H = 1600, 900


def label_path(img: Path) -> Path:
    return img.parent.parent.parent / "labels" / img.parent.name / f"{img.stem}.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", help="file danh sách ảnh (một đường dẫn mỗi dòng)")
    ap.add_argument("--val", help="thư mục ảnh val (xáo trộn seed rồi lấy --limit, giống zeroshot_compare)")
    ap.add_argument("--remap", default="", help="ví dụ D:=E:")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="bỏ N ảnh đầu sau khi xáo trộn (lấy phần bù của một tập --limit trước)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.list:
        lines = [ln.strip() for ln in Path(a.list).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if a.remap:
            src, dst = a.remap.split("=")
            lines = [ln.replace(src, dst, 1) if ln.startswith(src) else ln for ln in lines]
        imgs = [Path(p) for p in lines]
        if a.limit or a.skip:
            random.Random(a.seed).shuffle(imgs)  # lấy ngẫu nhiên khi chỉ dùng một phần danh sách
    else:
        imgs = sorted(p for p in Path(a.val).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        random.Random(a.seed).shuffle(imgs)
    imgs = imgs[a.skip:]
    if a.limit:
        imgs = imgs[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    folders = {str(p.parent) for p in imgs}
    assert len(folders) == 1, f"ảnh phải cùng một thư mục: {folders}"
    images, anns = [], []
    n_cls = [0] * len(NAMES)
    for i, p in enumerate(imgs):
        images.append({"id": i + 1, "file_name": p.name, "width": W, "height": H})
        lp = label_path(p)
        if not lp.is_file():
            continue
        for ln in lp.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if len(v) != 5:
                continue
            c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
            x, y, w, h = (cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H
            if w < 1 or h < 1:
                continue
            anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": c + 1, "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                         "area": round(w * h, 1), "iscrowd": 0, "segmentation": []})
            n_cls[c] += 1
    coco = {"info": {"description": "nuImages -> SAM3 fine-tune"}, "licenses": [],
            "categories": [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(NAMES)],
            "images": images, "annotations": anns}
    (out / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    (out / "img_folder.txt").write_text(folders.pop(), encoding="utf-8")
    print(f"{len(images)} ảnh, {len(anns)} box; theo lớp: " + ", ".join(f"{n} {k}" for n, k in zip(NAMES, n_cls)), flush=True)


if __name__ == "__main__":
    main()
