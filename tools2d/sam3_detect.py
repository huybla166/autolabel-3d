"""SAM 3 / 3.1 làm detector zero-shot (prompt chữ) so với YOLOE gốc zero-shot và YOLOE v2 fine-tune, trên cùng ảnh
nuImages val (box 2D vẽ tay). Bổ sung cho mục 3d của report: so sánh cùng điều kiện zero-shot, và là chỗ cắm bản
SAM 3 fine-tune sau này (--sam đường_dẫn.pt).

    python tools2d/sam3_detect.py --data E:/Data/nuimages_yolo/data.yaml --sam weights/sam3.1_multiplex.pt \
        --n 1000 --out results/sam3_detect

Mỗi ảnh mã hoá một lần, 10 cụm từ lớp đưa theo nhóm --chunk (SAM 3 tốn ~1 GB VRAM mỗi cụm từ). Box trùng giữa các
lớp được gộp bằng fuse_detections của sản phẩm (IoU 0.55). AP50 tính bằng generalize.evaluate (nội suy 101 điểm).
Kết quả: <out>/sam3_detect.json, sam3_detect.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generalize import evaluate, yolo_labels  # noqa: E402
from self_train import NU_NAMES, list_images  # noqa: E402

PROMPTS = {  # cụm từ cho SAM 3 (nhiều cụm cho một lớp thì lấy hợp), chỉ số = lớp nuImages
    0: ["car"], 1: ["truck"], 2: ["bus"], 3: ["trailer"], 4: ["construction vehicle"], 5: ["pedestrian"],
    6: ["bicycle"], 7: ["motorcycle"], 8: ["traffic cone"], 9: ["barrier"],
}  # fmt: skip


def run_yoloe(weights: str, imgs: list[Path], imgsz: int, device: str, zero_shot: bool) -> tuple[dict, float]:
    from ultralytics import YOLOE

    m = YOLOE(weights)
    if zero_shot:
        m.set_classes(NU_NAMES, m.get_text_pe(NU_NAMES))
    preds, t0 = {}, time.perf_counter()
    for p in imgs:
        r = m.predict(str(p), imgsz=imgsz, conf=0.01, device=device, verbose=False)[0]
        h, w = r.orig_shape
        preds[p.stem] = [[x1 / w, y1 / h, x2 / w, y2 / h, float(s), int(c)]
                         for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True)]  # fmt: skip
    return preds, (time.perf_counter() - t0) / max(len(imgs), 1)


def run_sam3(weights: str, imgs: list[Path], imgsz: int, device: str, chunk: int, conf: float) -> tuple[dict, float]:
    from ultralytics.models.sam import SAM3SemanticPredictor

    from src.services.detectors.fusion import fuse_detections

    pred = SAM3SemanticPredictor(overrides={"conf": conf, "task": "segment", "mode": "predict", "model": weights,
                                            "imgsz": imgsz, "device": device, "half": True, "verbose": False, "save": False})  # fmt: skip
    phrases = [(c, ph) for c, lst in PROMPTS.items() for ph in lst]
    preds, t0 = {}, time.perf_counter()
    for p in imgs:
        pred.set_image(str(p))
        boxes = []
        for s in range(0, len(phrases), chunk):
            part = phrases[s:s + chunk]
            res = pred(text=[ph for _, ph in part])
            for r in res if isinstance(res, list) else [res]:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                h, w = r.orig_shape
                for (x1, y1, x2, y2), sc, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True):
                    c = part[int(k)][0] if int(k) < len(part) else part[0][0]
                    boxes.append({"bbox": [x1, y1, x2, y2], "score": float(sc), "label": NU_NAMES[c], "cls": c})
        fused = _fuse(boxes, fuse_detections)
        h, w = r.orig_shape if boxes else (1, 1)
        preds[p.stem] = [[b["bbox"][0] / w, b["bbox"][1] / h, b["bbox"][2] / w, b["bbox"][3] / h, b["score"], b["cls"]] for b in fused]
    return preds, (time.perf_counter() - t0) / max(len(imgs), 1)


def _fuse(boxes: list[dict], fuse_detections) -> list[dict]:
    """Gộp box trùng (cùng vật, nhiều cụm từ) bằng hàm gộp của sản phẩm; nếu chữ ký khác thì gộp NMS đơn giản."""
    try:
        from src.models.schemas import Detection

        dets = [Detection(bbox=b["bbox"], score=b["score"], label=b["label"], models={"sam3": b["score"]}) for b in boxes]
        out = fuse_detections({"sam3": dets}, 0.55)
        name_to_cls = {n: i for i, n in enumerate(NU_NAMES)}
        return [{"bbox": list(d.bbox), "score": float(d.score), "label": d.label, "cls": name_to_cls.get(d.label, 0)} for d in out]
    except Exception:  # noqa: BLE001 — chữ ký fuse_detections có thể khác; NMS theo IoU 0.55
        from self_train import iou

        keep = []
        for b in sorted(boxes, key=lambda b: -b["score"]):
            if all(iou(b["bbox"], k["bbox"]) < 0.55 for k in keep):
                keep.append(b)
        return keep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--sam", nargs="*", default=["weights/sam3.1_multiplex.pt"], help="trọng số SAM 3.x (tên=đường_dẫn hoặc đường_dẫn)")
    ap.add_argument("--yoloe", default="weights/yoloe-26l-multidomain-1280.pt")
    ap.add_argument("--yoloe-base", default="yoloe-26l-seg.pt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--imgsz", type=int, default=1008)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sam3_detect")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    import yaml

    d = yaml.safe_load(Path(a.data).read_text(encoding="utf-8"))
    base = Path(d.get("path") or Path(a.data).parent)
    if not base.is_dir():  # data.yaml ghi ổ đĩa cũ (D:/ -> E:/): lấy thư mục chứa data.yaml
        base = Path(a.data).parent
    val_dir = base / d["val"]
    imgs = list_images(val_dir)
    random.Random(0).shuffle(imgs)
    imgs = imgs[: 20 if a.smoke else a.n]
    labels = {p.stem: yolo_labels(p) for p in imgs}
    classes = list(range(len(NU_NAMES)))
    results = {"images": len(imgs), "models": {}}
    prev = a.out / "sam3_detect.json"
    if prev.is_file():
        old = json.loads(prev.read_text(encoding="utf-8"))
        if old.get("images") == len(imgs):
            results["models"] = old["models"]

    def done(name: str) -> bool:
        return name in results["models"]

    if not done("yoloe_v2"):
        preds, sec = run_yoloe(a.yoloe, imgs, 1280, a.device, zero_shot=False)
        results["models"]["yoloe_v2"] = {**evaluate(preds, labels, classes), "seconds_per_image": round(sec, 3)}
        print("yoloe_v2", results["models"]["yoloe_v2"]["mAP50"], flush=True)
    if not done("yoloe_zero_shot"):
        preds, sec = run_yoloe(a.yoloe_base, imgs, 1280, a.device, zero_shot=True)
        results["models"]["yoloe_zero_shot"] = {**evaluate(preds, labels, classes), "seconds_per_image": round(sec, 3)}
        print("yoloe_zero_shot", results["models"]["yoloe_zero_shot"]["mAP50"], flush=True)
    (a.out / "sam3_detect.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    for spec in a.sam:
        name, _, path = spec.partition("=")
        if not path:
            name, path = Path(spec).stem, spec
        if done(name):
            continue
        if not Path(path).is_file():
            print(f"{path}: không thấy file (tải tay từ Hugging Face), bỏ qua", flush=True)
            results["models"][name] = {"missing": True}
            continue
        preds, sec = run_sam3(path, imgs, a.imgsz, a.device, a.chunk, a.conf)
        results["models"][name] = {**evaluate(preds, labels, classes), "seconds_per_image": round(sec, 3)}
        print(name, results["models"][name]["mAP50"], flush=True)
        (a.out / "sam3_detect.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = [f"# SAM 3.x zero-shot so với YOLOE — nuImages val {len(imgs)} ảnh, AP50", "",
             "| Mô hình | mAP50 | s / ảnh | " + " | ".join(NU_NAMES) + " |", "|---|---|---|" + "---|" * len(NU_NAMES)]
    for name, v in results["models"].items():
        if v.get("missing"):
            lines.append(f"| {name} | chưa có trọng số | | " + " | " * len(NU_NAMES))
            continue
        per = v["per_class"]
        lines.append(f"| {name} | {v['mAP50']:.3f} | {v['seconds_per_image']} | " + " | ".join(f"{per.get(c, {}).get('ap50', 0):.2f}" for c in NU_NAMES) + " |")
    (a.out / "sam3_detect.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("xong:", a.out, flush=True)


if __name__ == "__main__":
    main()
