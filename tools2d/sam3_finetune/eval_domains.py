"""Chấm SAM 3.1 (gốc / fine-tune) ở miền chưa thấy — BDD100K val (ngày / đêm / mưa) và KITTI val — cùng tập con, cùng
bộ chấm với tools2d/generalize.py, và đặt cạnh YOLOE v2 (g2) / YOLOE gốc (zeroshot) đọc từ dự đoán đã cache của generalize.

    python eval_domains.py --repo P-130-eval --gen results/generalize --set bdd --n 1000 --ckpt weights/sam3.1_multiplex.pt --tag base --out results/sam3ft_domains
Chỉ prompt các lớp có trong tập (BDD 6 lớp, KITTI 3 lớp); box chuẩn hoá [0, 1] như nhãn của generalize.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

from eval_sam3 import PROMPTS, load_ckpt_for_meta

NU_ORDER = ["car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "bicycle", "motorcycle", "traffic_cone", "barrier"]
SUBSETS = {"day": lambda a: a.get("timeofday") == "daytime", "night": lambda a: a.get("timeofday") == "night",
           "rain": lambda a: a.get("weather") == "rainy"}  # fmt: skip


def pick(d: dict, n: int, seed: int = 0) -> list[str]:
    stems = sorted(d["labels"])
    if n and len(stems) > n:
        stems = sorted(random.Random(seed).sample(stems, n))
    return stems


def fix_path(p: str) -> str:
    """Tập của generalize ghi đường dẫn ổ D: cũ; ổ dữ liệu nay là E:."""
    if not Path(p).exists() and p[:2].upper() == "D:":
        q = "E:" + p[2:]
        if Path(q).exists():
            return q
    return p


def run_sam(a, d: dict, stems: list[str], cache: Path) -> dict:
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    todo = [s for s in stems if not (cache / f"{s}.json").is_file()]
    if todo:
        model = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device="cuda", eval_mode=True)
        sd = {k.replace("detector.", "", 1): v for k, v in load_ckpt_for_meta(a.ckpt)["model"].items() if k.startswith("detector.")}
        if a.fill_from:
            base = {k.replace("detector.", "", 1): v for k, v in load_ckpt_for_meta(a.fill_from)["model"].items() if k.startswith("detector.")}
            sd = {**{k: v for k, v in base.items() if k not in sd}, **sd}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"nạp {a.ckpt}: thiếu {len(missing)} khoá, thừa {len(unexpected)}", flush=True)
        proc = Sam3Processor(model, confidence_threshold=a.threshold)
        classes = [NU_ORDER[c] for c in d["classes"]]
        t0 = time.perf_counter()
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        for i, s in enumerate(todo):
            im = Image.open(fix_path(d["images"][s])).convert("RGB")
            w, h = im.size
            state = proc.set_image(im)
            rows = []
            for label in classes:
                for ph in PROMPTS[label]:
                    st = proc.set_text_prompt(ph, state)
                    for b, sc in zip(st["boxes"].tolist(), st["scores"].tolist(), strict=True):
                        rows.append([b[0] / w, b[1] / h, b[2] / w, b[3] / h, float(sc), NU_ORDER.index(label)])
            keep = []
            for r in sorted(rows, key=lambda r: -r[4]):  # gộp box trùng cùng lớp từ nhiều cụm từ (NMS 0.55)
                if not any(k[5] == r[5] and _iou(k, r) >= 0.55 for k in keep):
                    keep.append([round(v, 5) for v in r[:4]] + [round(r[4], 4), r[5]])
            (cache / f"{s}.json").write_text(json.dumps(keep), encoding="utf-8")
            if (i + 1) % 50 == 0:
                print(f"  {a.tag}/{a.set}: {i + 1}/{len(todo)}, {(time.perf_counter() - t0) / (i + 1):.2f} s / ảnh", flush=True)
        (cache / "_time.json").write_text(json.dumps({"seconds_per_image": round((time.perf_counter() - t0) / len(todo), 3)}), encoding="utf-8")
    return {s: json.loads((cache / f"{s}.json").read_text(encoding="utf-8")) for s in stems}


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def score(evaluate, preds: dict, d: dict, stems: list[str]) -> dict:
    row = {"all": evaluate(preds, d["labels"], d["classes"], stems)}
    if "attrs" in d:
        for name, f in SUBSETS.items():
            st = [s for s in stems if f(d["attrs"].get(s, {}))]
            if st:
                row[name] = evaluate(preds, d["labels"], d["classes"], st)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="repo P-130 (lấy tools2d/generalize.py)")
    ap.add_argument("--gen", required=True, type=Path, help="thư mục kết quả generalize (sets/, preds/)")
    ap.add_argument("--set", required=True, choices=["bdd", "kitti"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--fill-from", default="")
    ap.add_argument("--tag", default="", help="tên mô hình SAM; bỏ trống = chỉ chấm lại bảng")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo) / "tools2d"))
    from generalize import evaluate

    a.out.mkdir(parents=True, exist_ok=True)
    d = json.loads((a.gen / "sets" / f"{a.set}.json").read_text(encoding="utf-8"))
    stems = pick(d, a.n)
    jf = a.out / "domains.json"
    allr = json.loads(jf.read_text(encoding="utf-8")) if jf.is_file() else {}
    res = allr.setdefault(a.set, {})
    for tag, name in (("g2", "YOLOE v2 (fine-tune)"), ("zeroshot", "YOLOE-26 l gốc (zero-shot)")):
        f = a.gen / "preds" / f"{tag}__{a.set}.json"
        if f.is_file() and name not in res:
            res[name] = score(evaluate, json.loads(f.read_text(encoding="utf-8")), d, stems)
    if a.tag:
        cache = a.out / "cache" / f"{a.tag}__{a.set}"
        cache.mkdir(parents=True, exist_ok=True)
        preds = run_sam(a, d, stems, cache)
        res[f"SAM 3.1 {a.tag}"] = score(evaluate, preds, d, stems)
        tf = cache / "_time.json"
        if tf.is_file():
            res[f"SAM 3.1 {a.tag}"]["seconds_per_image"] = json.loads(tf.read_text(encoding="utf-8"))["seconds_per_image"]
    jf.write_text(json.dumps(allr, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = ["# SAM 3.1 và YOLOE ở miền chưa thấy (AP50, cùng tập con, bộ chấm tools2d/generalize.py)", ""]
    for s, rows in allr.items():
        cols = ["all"] + [c for c in SUBSETS if any(c in r for r in rows.values())]
        names = [NU_ORDER[c] for c in (d if s == a.set else json.loads((a.gen / "sets" / f"{s}.json").read_text(encoding="utf-8")))["classes"]]
        lines += [f"## {s.upper()} ({next(iter(rows.values()))['all']['images']} ảnh)", "",
                  "| Mô hình | " + " | ".join(cols) + (" | " + " | ".join(names) if names else "") + " |",
                  "|---|" + "---|" * (len(cols) + len(names))]
        for m, r in rows.items():
            per = r["all"]["per_class"]
            lines.append(f"| {m} | " + " | ".join(f"{r[c]['mAP50']:.3f} ({r[c]['images']})" if c in r else "" for c in cols)
                         + (" | " + " | ".join(f"{per.get(n.replace('_', ' '), {}).get('ap50', 0):.2f}" for n in names) if names else "") + " |")
        lines.append("")
    (a.out / "domains.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
