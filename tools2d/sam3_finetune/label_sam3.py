"""SAM 3.1 (gốc hoặc fine-tune) gán nhãn máy cho một danh sách ảnh: 10 lớp, cụm từ prompt của config, NMS 0.55 cùng lớp.
Ra JSON {stem: [[x1, y1, x2, y2, score, cls], ...]} toạ độ chuẩn hoá [0, 1] (định dạng dự đoán của generalize.py).

    python label_sam3.py --list picked.txt --ckpt logs_ft2/checkpoints/checkpoint.pt --fill-from weights/sam3.1_multiplex.pt --out sam3.json
"""
import argparse
import json
import time
from pathlib import Path

from eval_sam3 import PROMPTS, load_ckpt_for_meta

NU_ORDER = ["car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "bicycle", "motorcycle", "traffic_cone", "barrier"]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, type=Path, help="file mỗi dòng một đường dẫn ảnh")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fill-from", default="")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    imgs = [ln.strip() for ln in a.list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = json.loads(a.out.read_text(encoding="utf-8")) if a.out.is_file() else {}
    todo = [p for p in imgs if Path(p).stem not in out]
    if todo:
        model = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device="cuda", eval_mode=True)
        sd = {k.replace("detector.", "", 1): v for k, v in load_ckpt_for_meta(a.ckpt)["model"].items() if k.startswith("detector.")}
        if a.fill_from:
            base = {k.replace("detector.", "", 1): v for k, v in load_ckpt_for_meta(a.fill_from)["model"].items() if k.startswith("detector.")}
            sd = {**{k: v for k, v in base.items() if k not in sd}, **sd}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"nạp {a.ckpt}: thiếu {len(missing)} khoá, thừa {len(unexpected)}; {len(todo)} ảnh", flush=True)
        proc = Sam3Processor(model, confidence_threshold=a.threshold)
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        t0 = time.perf_counter()
        for i, p in enumerate(todo):
            im = Image.open(p).convert("RGB")
            w, h = im.size
            state = proc.set_image(im)
            rows = []
            for label, phrases in PROMPTS.items():
                for ph in phrases:
                    st = proc.set_text_prompt(ph, state)
                    for b, s in zip(st["boxes"].tolist(), st["scores"].tolist(), strict=True):
                        rows.append([b[0] / w, b[1] / h, b[2] / w, b[3] / h, float(s), NU_ORDER.index(label)])
            keep = []
            for r in sorted(rows, key=lambda r: -r[4]):
                if not any(k[5] == r[5] and iou(k, r) >= 0.55 for k in keep):
                    keep.append([round(v, 5) for v in r[:4]] + [round(r[4], 4), r[5]])
            out[Path(p).stem] = keep
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                a.out.write_text(json.dumps(out), encoding="utf-8")
                print(f"  {i + 1}/{len(todo)}, {(time.perf_counter() - t0) / (i + 1):.2f} s / ảnh", flush=True)
    a.out.write_text(json.dumps(out), encoding="utf-8")
    print(f"xong: {a.out} ({len(out)} ảnh, {sum(map(len, out.values()))} box)", flush=True)


if __name__ == "__main__":
    main()
