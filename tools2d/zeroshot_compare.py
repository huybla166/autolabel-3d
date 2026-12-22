"""So các detector zero-shot (prompt chữ, không train trên nuImages) với nhau trên cùng ảnh nuImages val (box 2D vẽ tay),
cùng 10 lớp, cùng cụm từ prompt của configs/autolabel.yaml. Mục đích: biết mô hình nền nào mạnh nhất khi chưa fine-tune,
thay vì so mô hình zero-shot với mô hình đã fine-tune (so lệch). Mô hình fine-tune v2 chỉ là dòng tham chiếu tách riêng.

    python tools2d/zeroshot_compare.py --data E:/Data/nuimages_yolo/data.yaml --n 1000 --out results/zeroshot

Mô hình (tên=cách chạy; bỏ qua mô hình thiếu trọng số / thiếu gói, ghi "thiếu" vào kết quả):
  yoloe-26l, yoloe-26m    YOLOE-26 gốc (ultralytics), prompt chữ qua MobileCLIP2 — detector "yoloe" của sản phẩm với trọng số gốc
  yolo-world-x, -l        YOLO-World v2 (ultralytics) — detector "yolo_world" của sản phẩm
  gdino-tiny, gdino-base  Grounding DINO (transformers) — detector "grounding_dino" của sản phẩm
  owlv2-base              OWLv2 (transformers, google/owlv2-base-patch16-ensemble)
  florence2-large-ft      Florence-2 phrase grounding — detector "florence2" của sản phẩm (không có điểm tin cậy: chỉ P / R / F1)
  sam3, sam3.1            SAM 3 / 3.1 (ultralytics SAM3SemanticPredictor) nếu có weights/sam3*.pt (gated trên Hugging Face)
  v2 (tham chiếu)         YOLOE-26l fine-tune nuImages+KITTI+BDD của sản phẩm — không phải zero-shot
Mỗi mô hình: dự đoán cache theo ảnh trong <out>/cache/<tên>/ (đổi tham số thì xoá cache). Chấm: mAP50 (generalize.evaluate,
nội suy 101 điểm, lớp ngoài taxonomy bỏ), P / R / F1 ở IoU 0,5 tại ngưỡng điểm cho F1 cao nhất và tại 0,30 (ngưỡng giữ
box của sản phẩm), giây / ảnh, VRAM đỉnh. Kết quả: <out>/zeroshot_compare.json, zeroshot_compare.md.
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
from self_train import NU_NAMES, iou, list_images  # noqa: E402

CLS_OF = {n.replace(" ", "_"): i for i, n in enumerate(NU_NAMES)}  # lớp nội bộ (config) -> chỉ số nuImages
ZERO_SHOT = {  # tên -> (detector của sản phẩm | "owlv2" | "sam3", ghi đè config)
    "yoloe-26l": ("yoloe", {"detection.yoloe.weights": "yoloe-26l-seg.pt"}),
    "yoloe-26m": ("yoloe", {"detection.yoloe.weights": "yoloe-26m-seg.pt"}),
    "yolo-world-x": ("yolo_world", {"detection.yolo_world.weights": "yolov8x-worldv2.pt"}),
    "yolo-world-l": ("yolo_world", {"detection.yolo_world.weights": "yolov8l-worldv2.pt"}),
    "gdino-tiny": ("grounding_dino", {"detection.grounding_dino.model_id": "IDEA-Research/grounding-dino-tiny"}),
    "gdino-base": ("grounding_dino", {"detection.grounding_dino.model_id": "IDEA-Research/grounding-dino-base"}),
    "owlv2-base": ("owlv2", {"model_id": "google/owlv2-base-patch16-ensemble"}),
    "florence2-large-ft": ("florence2", {"detection.florence2.model_id": "florence-community/Florence-2-large-ft"}),
    "sam3": ("sam3", {"weights": "weights/sam3.pt"}),
    "sam3.1": ("sam3", {"weights": "weights/sam3.1_multiplex.pt"}),
}
REFERENCE = {"v2 (fine-tune, tham chiếu)": ("yoloe", {"detection.yoloe.weights": "weights/yoloe-26l-multidomain-1280.pt"})}
DEFAULT = ["yoloe-26l", "yoloe-26m", "yolo-world-x", "yolo-world-l", "gdino-tiny", "gdino-base", "owlv2-base",
           "florence2-large-ft", "sam3", "sam3.1"]  # fmt: skip


def set_config(config, overrides: dict) -> None:
    from metric_sim import set_config as _set

    _set(config, [f"{k}={v}" for k, v in overrides.items()])


class Owlv2:
    """OWLv2 (transformers): mỗi cụm từ một truy vấn, nhãn trả về = chỉ số truy vấn."""

    def __init__(self, config, model_id: str, device: str, threshold: float):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch, self.device, self.threshold = torch, device, threshold
        self.prompt_to_class = config.prompt_to_class()
        self.prompts = list(self.prompt_to_class)
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()

    def detect(self, paths: list[Path]):
        from PIL import Image

        from src.models.schemas import Detection

        out = []
        for p in paths:
            im = Image.open(p).convert("RGB")
            inputs = self.processor(text=[self.prompts], images=im, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                res = self.model(**inputs)
            # OWLv2 đệm ảnh thành vuông: target_sizes theo cạnh dài để toạ độ trả về đúng ảnh gốc
            side = max(im.size)
            # transformers 5.x bỏ post_process_object_detection, chỉ còn post_process_grounded_object_detection
            post = getattr(self.processor, "post_process_grounded_object_detection", None) or self.processor.post_process_object_detection
            r = post(res, threshold=self.threshold, target_sizes=self.torch.tensor([[side, side]]).to(self.device))[0]
            dets = []
            for box, sc, lb in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist(), strict=True):
                x1, y1, x2, y2 = (max(0.0, min(v, lim)) for v, lim in zip(box, (im.width, im.height, im.width, im.height), strict=True))
                dets.append(Detection(bbox=[x1, y1, x2, y2], label=self.prompt_to_class[self.prompts[int(lb)]], score=float(sc), models={"owlv2": float(sc)}))
            out.append(dets)
        return out


class Sam3:
    """SAM 3 / 3.1 semantic (prompt chữ) qua ultralytics; gộp box trùng giữa các cụm từ bằng fuse_detections."""

    def __init__(self, config, weights: str, device: str, threshold: float, imgsz: int = 1008, chunk: int = 5):
        from ultralytics.models.sam import SAM3SemanticPredictor

        self.prompt_to_class = config.prompt_to_class()
        self.prompts = list(self.prompt_to_class)
        self.chunk = chunk
        self.pred = SAM3SemanticPredictor(overrides={"conf": threshold, "task": "segment", "mode": "predict", "model": weights,
                                                     "imgsz": imgsz, "device": device, "half": True, "verbose": False, "save": False})  # fmt: skip

    def detect(self, paths: list[Path]):
        from src.models.schemas import Detection
        from src.services.detectors.fusion import fuse_detections

        out = []
        for p in paths:
            self.pred.set_image(str(p))
            dets = []
            for s in range(0, len(self.prompts), self.chunk):
                part = self.prompts[s:s + self.chunk]
                res = self.pred(text=part)
                for r in res if isinstance(res, list) else [res]:
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    for box, sc, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True):
                        ph = part[int(k)] if int(k) < len(part) else part[0]
                        dets.append(Detection(bbox=box, label=self.prompt_to_class[ph], score=float(sc), models={"sam3": float(sc)}))
            out.append(fuse_detections({"sam3": dets}, 0.55))
        return out


def method_of(spec: tuple) -> str:
    """Phiên bản cách chấm của một mô hình: đổi thì kết quả cũ (cache) bị tính lại."""
    return {"grounding_dino": "tok"}.get(spec[0], "")  # tok: lớp lấy theo token logit, không qua ghép cụm từ của transformers


def build(name: str, spec: tuple, config, device: str, threshold: float):
    kind, ov = spec
    if kind == "owlv2":
        return Owlv2(config, ov["model_id"], device, threshold)
    if kind == "sam3":
        if not Path(ov["weights"]).is_file():
            raise FileNotFoundError(ov["weights"])
        return Sam3(config, ov["weights"], device, threshold)
    from src.services.detectors import build_detector

    set_config(config, ov)
    config.detection.score_threshold = threshold
    if kind == "grounding_dino":
        config.detection.grounding_dino.box_threshold = threshold
        config.detection.grounding_dino.text_threshold = threshold
    if kind == "yoloe":
        config.detection.yoloe.extra_open_vocab = False
    return build_detector(kind, config)


def predict(name: str, spec: tuple, imgs: list[Path], a, config) -> tuple[dict, dict]:
    """{stem: [[x1,y1,x2,y2,score,cls]] chuẩn hoá} + {seconds_per_image, vram_gb}; cache theo ảnh."""
    import torch
    from PIL import Image

    cache = a.out / "cache" / (name + (f"-{method_of(spec)}" if method_of(spec) else ""))
    cache.mkdir(parents=True, exist_ok=True)
    preds, todo = {}, []
    for p in imgs:
        cf = cache / f"{p.stem}.json"
        if cf.is_file():
            preds[p.stem] = json.loads(cf.read_text(encoding="utf-8"))
        else:
            todo.append(p)
    info = {"seconds_per_image": None, "vram_gb": None}
    tf = cache / "_time.json"
    if tf.is_file():
        info = json.loads(tf.read_text(encoding="utf-8"))
    if todo:
        det = build(name, spec, config, a.device, a.threshold)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            for p, dets in zip(chunk, det.detect(chunk), strict=True):
                w, h = Image.open(p).size
                rows = [[d.bbox[0] / w, d.bbox[1] / h, d.bbox[2] / w, d.bbox[3] / h, float(d.score), CLS_OF[d.label]]
                        for d in dets if d.label in CLS_OF]  # fmt: skip
                preds[p.stem] = rows
                (cache / f"{p.stem}.json").write_text(json.dumps(rows), encoding="utf-8")
            if (i // a.batch) % 20 == 0:
                print(f"  {name}: {i + len(chunk)}/{len(todo)} ảnh, {(time.perf_counter() - t0) / (i + len(chunk)):.2f} s / ảnh", flush=True)
        info = {"seconds_per_image": round((time.perf_counter() - t0) / len(todo), 3),
                "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}  # fmt: skip
        tf.write_text(json.dumps(info), encoding="utf-8")
        del det
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return preds, info


def prf(preds: dict, labels: dict, score: float) -> dict:
    """P / R / F1 ở IoU 0,5, cùng lớp, ghép tham lam theo điểm, chỉ box có điểm >= score."""
    tp = fp = n_gt = 0
    for s, gts in labels.items():
        n_gt += len(gts)
        used = [False] * len(gts)
        for p in sorted((p for p in preds.get(s, []) if p[4] >= score), key=lambda p: -p[4]):
            best, bi = 0.5, -1
            for i, g in enumerate(gts):
                if not used[i] and int(g[4]) == int(p[5]):
                    v = iou(p, g)
                    if v >= best:
                        best, bi = v, i
            if bi >= 0:
                used[bi] = True
                tp += 1
            else:
                fp += 1
    p_ = tp / max(tp + fp, 1)
    r_ = tp / max(n_gt, 1)
    return {"score": score, "P": round(p_, 4), "R": round(r_, 4), "F1": round(2 * p_ * r_ / max(p_ + r_, 1e-9), 4), "boxes": tp + fp}


def best_f1(preds: dict, labels: dict) -> dict:
    best = None
    for t in [x / 100 for x in range(1, 96, 2)]:
        r = prf(preds, labels, t)
        if best is None or r["F1"] > best["F1"]:
            best = r
    return best


def score(preds: dict, labels: dict, info: dict) -> dict:
    classes = list(range(len(NU_NAMES)))
    ev = evaluate(preds, labels, classes)
    return {**ev, **info, "at_best": best_f1(preds, labels), "at_030": prf(preds, labels, 0.30)}


def write_md(r: dict, path: Path) -> None:
    lines = [f"# Detector zero-shot so với nhau — nuImages val {r['images']} ảnh, 10 lớp, cùng prompt của configs/autolabel.yaml", "",
             f"Ngưỡng điểm lúc dự đoán {r['threshold']} (để tính AP). P / R / F1 ở IoU 0,5 tại ngưỡng cho F1 cao nhất (trong ngoặc) và tại 0,30 "
             "(ngưỡng giữ box của sản phẩm). Florence-2 không có điểm tin cậy: mọi box điểm như nhau, mAP50 không có ý nghĩa, chỉ đọc P / R.", "",
             "| Mô hình | mAP50 | F1 (ngưỡng) | P / R tại ngưỡng đó | P / R / F1 tại 0,30 | s / ảnh | VRAM GB | " + " | ".join(NU_NAMES) + " |",
             "|---|---|---|---|---|---|---|" + "---|" * len(NU_NAMES)]  # fmt: skip

    def row(name: str, v: dict) -> str:
        if v.get("missing"):
            return f"| {name} | — thiếu: {v['missing']} | | | | | | " + " | " * len(NU_NAMES)
        per, b, c = v["per_class"], v["at_best"], v["at_030"]
        ap = f"{v['mAP50']:.3f}" if not v.get("no_score") else "(—)"
        return (f"| {name} | {ap} | {b['F1']:.3f} ({b['score']:.2f}) | {b['P']:.2f} / {b['R']:.2f} | {c['P']:.2f} / {c['R']:.2f} / {c['F1']:.2f} | "
                f"{v.get('seconds_per_image')} | {v.get('vram_gb')} | " + " | ".join(f"{per.get(n, {}).get('ap50', 0):.2f}" for n in NU_NAMES) + " |")

    for name in r["order"]:
        lines.append(row(name, r["models"][name]))
    if r.get("reference"):
        lines += ["", "Tham chiếu (không phải zero-shot — đã fine-tune trên nuImages train, chỉ để biết khoảng cách):", "",
                  lines[4], lines[5]]
        for name, v in r["reference"].items():
            lines.append(row(name, v))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "autolabel.yaml"))
    ap.add_argument("--models", nargs="*", default=DEFAULT, help=f"trong {list(ZERO_SHOT)}")
    ap.add_argument("--reference", action="store_true", help="chạy thêm mô hình fine-tune v2 làm dòng tham chiếu")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--threshold", type=float, default=0.05, help="ngưỡng điểm lúc dự đoán (thấp để tính AP)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "zeroshot")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    import yaml

    from src.models.qa_config import load_autolabel_config

    d = yaml.safe_load(Path(a.data).read_text(encoding="utf-8"))
    base = Path(d.get("path") or Path(a.data).parent)
    if not base.is_dir():
        base = Path(a.data).parent
    imgs = list_images(base / d["val"])
    random.Random(0).shuffle(imgs)
    imgs = imgs[: 20 if a.smoke else a.n]
    labels = {p.stem: yolo_labels(p) for p in imgs}
    print(f"{len(imgs)} ảnh val, {sum(len(v) for v in labels.values())} vật", flush=True)

    jf = a.out / "zeroshot_compare.json"
    results = {"images": len(imgs), "threshold": a.threshold, "order": [], "models": {}, "reference": {}}
    if jf.is_file():
        old = json.loads(jf.read_text(encoding="utf-8"))
        if old.get("images") == len(imgs):
            results["models"], results["reference"] = old.get("models", {}), old.get("reference", {})
    todo = [(n, ZERO_SHOT[n], results["models"]) for n in a.models]
    if a.reference:
        todo += [(n, s, results["reference"]) for n, s in REFERENCE.items()]
    for name, spec, bucket in todo:
        if name in bucket and not bucket[name].get("missing") and bucket[name].get("method", "") == method_of(spec):
            continue
        print("==", name, flush=True)
        config = load_autolabel_config(a.config)
        try:
            preds, info = predict(name, spec, imgs, a, config)
        except Exception as e:  # noqa: BLE001 — thiếu trọng số / gói / không tải được / API đổi: ghi lại, chạy mô hình khác
            bucket[name] = {"missing": f"{type(e).__name__}: {str(e)[:160]}"}
            print(f"   bỏ qua: {bucket[name]['missing']}", flush=True)
            jf.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
            continue
        bucket[name] = {**score(preds, labels, info), "method": method_of(spec)}
        if spec[0] == "florence2":
            bucket[name]["no_score"] = True
        print(f"   mAP50 {bucket[name]['mAP50']:.3f}, F1 {bucket[name]['at_best']['F1']:.3f}, {info}", flush=True)
        jf.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    results["order"] = [n for n in a.models if n in results["models"]]
    jf.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    write_md(results, a.out / "zeroshot_compare.md")
    print("xong:", a.out, flush=True)


if __name__ == "__main__":
    main()
