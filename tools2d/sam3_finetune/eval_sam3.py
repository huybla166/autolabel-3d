"""Chấm SAM 3 / 3.1 (trọng số gốc hoặc fine-tune) bằng API của Meta trên nuImages val, cùng cách chấm với
tools2d/zeroshot_compare.py của repo (mAP50 + P/R/F1 IoU 0,5, 10 lớp, prompt = cụm từ config).

    python eval_sam3.py --repo P-130-eval --data E:/Data/nuimages_yolo/data.yaml --ckpt weights/sam3.1_multiplex.pt --tag base --n 1000 --out results/sam3ft
Checkpoint của bộ train Meta ({"model": state_dict không có tiền tố detector.}) hoặc checkpoint gốc đều nạp được.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

PROMPTS = {  # lớp nội bộ -> cụm từ prompt (như configs/autolabel.yaml; mỗi lớp lấy cụm đầu)
    "car": ["car", "van", "suv"], "truck": ["truck", "pickup truck"], "bus": ["bus"], "trailer": ["trailer"],
    "construction_vehicle": ["excavator", "construction vehicle", "bulldozer"], "pedestrian": ["person", "pedestrian"],
    "bicycle": ["bicycle"], "motorcycle": ["motorcycle", "scooter"], "traffic_cone": ["traffic cone"], "barrier": ["barrier"],
}  # fmt: skip
NU_ORDER = ["car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "bicycle", "motorcycle", "traffic_cone", "barrier"]


def load_ckpt_for_meta(path: str):
    """Trả state_dict kiểu checkpoint gốc (có 'detector.'), từ checkpoint gốc hoặc checkpoint bộ train."""
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    if not any(k.startswith("detector.") for k in sd):
        sd = {"detector." + k: v for k, v in sd.items()}
    return {"model": sd}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--prompts", default="all", choices=["all", "first"], help="all: hợp mọi cụm từ của lớp (như sản phẩm); first: cụm đầu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fill-from", default="", help="checkpoint gốc để bù các khoá checkpoint fine-tune không có (đầu mask khi train với enable_segmentation false)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo) / "tools2d"))
    sys.path.insert(0, str(Path(a.repo)))
    import torch
    import yaml
    from generalize import evaluate, yolo_labels
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    from self_train import NU_NAMES, iou, list_images
    from zeroshot_compare import best_f1, prf

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = yaml.safe_load(Path(a.data).read_text(encoding="utf-8"))
    base = Path(d.get("path") or Path(a.data).parent)
    if not base.is_dir():
        base = Path(a.data).parent
    imgs = list_images(base / d["val"])
    random.Random(0).shuffle(imgs)
    imgs = imgs[: a.n]
    labels = {p.stem: yolo_labels(p) for p in imgs}

    cache = out / "cache" / a.tag
    cache.mkdir(parents=True, exist_ok=True)
    todo = [p for p in imgs if not (cache / f"{p.stem}.json").is_file()]
    if todo:
        model = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device="cuda", eval_mode=True)
        sd = {k.replace("detector.", "", 1): v for k, v in load_ckpt_for_meta(a.ckpt)["model"].items() if k.startswith("detector.")}
        if a.fill_from:  # bộ train Meta bỏ đầu mask (enable_segmentation false): lấy lại từ checkpoint gốc, box không đổi
            base = {k.replace("detector.", "", 1): v for k, v in load_ckpt_for_meta(a.fill_from)["model"].items() if k.startswith("detector.")}
            sd = {**{k: v for k, v in base.items() if k not in sd}, **sd}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"nạp {a.ckpt}: thiếu {len(missing)} khoá, thừa {len(unexpected)}", flush=True)
        proc = Sam3Processor(model, confidence_threshold=a.threshold)
        cls_of = {n: i for i, n in enumerate(NU_ORDER)}
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()  # như notebook của Meta: trọng số bf16
        for i, p in enumerate(todo):
            im = Image.open(p).convert("RGB")
            w, h = im.size
            state = proc.set_image(im)
            rows = []
            for label, phrases in PROMPTS.items():
                for ph in (phrases if a.prompts == "all" else phrases[:1]):
                    st = proc.set_text_prompt(ph, state)
                    for b, s in zip(st["boxes"].tolist(), st["scores"].tolist(), strict=True):
                        rows.append([b[0] / w, b[1] / h, b[2] / w, b[3] / h, float(s), cls_of[label]])
            # gộp box trùng cùng lớp từ nhiều cụm từ (NMS IoU 0.55, như fuse của sản phẩm)
            keep = []
            for r in sorted(rows, key=lambda r: -r[4]):
                if all(not (k[5] == r[5] and iou(r, k) >= 0.55) for k in keep):
                    keep.append(r)
            (cache / f"{p.stem}.json").write_text(json.dumps(keep), encoding="utf-8")
            if (i + 1) % 50 == 0:
                print(f"  {a.tag}: {i + 1}/{len(todo)}, {(time.perf_counter() - t0) / (i + 1):.2f} s / ảnh", flush=True)
        info = {"seconds_per_image": round((time.perf_counter() - t0) / len(todo), 3), "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        (cache / "_time.json").write_text(json.dumps(info), encoding="utf-8")
    info = json.loads((cache / "_time.json").read_text(encoding="utf-8")) if (cache / "_time.json").is_file() else {}
    preds = {p.stem: json.loads((cache / f"{p.stem}.json").read_text(encoding="utf-8")) for p in imgs}
    ev = evaluate(preds, labels, list(range(len(NU_NAMES))))
    res = {**ev, **info, "ckpt": a.ckpt, "tag": a.tag, "at_best": best_f1(preds, labels), "at_030": prf(preds, labels, 0.30)}
    jf = out / "sam3ft.json"
    allr = json.loads(jf.read_text(encoding="utf-8")) if jf.is_file() else {}
    allr[a.tag] = res
    jf.write_text(json.dumps(allr, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"# SAM 3.1 fine-tune — nuImages val {len(imgs)} ảnh (API Meta, ngưỡng {a.threshold})", "",
             "| Tag | mAP50 | F1 (ngưỡng) | P / R / F1 tại 0,30 | s / ảnh | VRAM | " + " | ".join(NU_NAMES) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(NU_NAMES)]
    for tag, v in allr.items():
        b, c, per = v["at_best"], v["at_030"], v["per_class"]
        lines.append(f"| {tag} | {v['mAP50']:.3f} | {b['F1']:.3f} ({b['score']:.2f}) | {c['P']:.2f} / {c['R']:.2f} / {c['F1']:.2f} | "
                     f"{v.get('seconds_per_image')} | {v.get('vram_gb')} | " + " | ".join(f"{per.get(n, {}).get('ap50', 0):.2f}" for n in NU_NAMES) + " |")
    (out / "sam3ft.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{a.tag}: mAP50 {res['mAP50']:.3f} F1 {res['at_best']['F1']:.3f} {info}", flush=True)


if __name__ == "__main__":
    main()
