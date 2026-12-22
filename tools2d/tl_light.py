"""Transfer learning nhẹ cho lớp yếu (YOLOE-26L, nuImages): trên CÙNG một tập frame đã gán nhãn, so với fine-tune toàn
mạng thông thường (kết quả có sẵn của al_sim.py) thì đóng băng backbone và / hoặc lặp lại frame có lớp yếu có giúp không?

    python tools2d/tl_light.py --data D:/Data/nuimages_yolo/data.yaml --set <al_sim>/sets/weak-r3.txt \
        --metrics <al_sim>/metrics/weak-r3.json --out <...>/results/tl_light

    freeze       đóng băng backbone (layer 0-10), chỉ học neck + head
    repeat       lặp lại frame có lớp yếu: số lần = 1 + 2 x trọng số lớn nhất của các lớp có trong frame,
                 trọng số lớp = (1 - AP50)^2 chuẩn hoá theo --metrics (lớp yếu nhất được lặp 3 lần)
    freeze+repeat cả hai
    epochs13     đối chứng cho repeat: không lặp frame nhưng train 13 epoch (cùng số bước với repeat trên tập 8.000 frame)

Mọi thứ khác giống al_sim.py (AdamW lr 2e-4, cos, 8 epoch, 1280 px, batch 4). Kết quả: <out>/summary.md, summary.json.
Mỗi bước chạy trong tiến trình riêng; chạy lại được.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from al_sim import class_weights, status  # noqa: E402

VARIANTS = ("freeze", "repeat", "freeze+repeat", "epochs13")
DEFAULT = ("freeze", "repeat", "freeze+repeat")
BACKBONE_LAYERS = 11


def setup(a) -> tuple[list[str], str]:
    from ultralytics.utils import YAML

    d = YAML.load(a.data)
    root = Path(d.get("path") or Path(a.data).parent)
    names = [d["names"][i] for i in sorted(d["names"])]
    val = (root / d["val"]).as_posix()
    if a.val_limit:
        vs = sorted(p for p in (root / d["val"]).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        random.Random(0).shuffle(vs)
        vt = a.out / "val_subset.txt"
        vt.write_text("\n".join(str(p) for p in sorted(vs[: a.val_limit])), encoding="utf-8")
        val = vt.as_posix()
    return names, val


def label_path(img: str) -> Path:
    p = Path(img)
    return p.parent.parent.parent / "labels" / p.parent.name / f"{p.stem}.txt"


def build_set(a, tag: str, names: list[str], val: str) -> Path:
    base = [ln for ln in a.set.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if a.limit:
        base = base[: a.limit]
    lines = base
    if "repeat" in tag:
        ap = {k: v["ap50"] for k, v in json.loads(a.metrics.read_text(encoding="utf-8"))["per_class"].items()}
        w = class_weights(ap, names)
        rng = random.Random(0)
        lines = []
        for img in base:
            lp = label_path(img)
            cls = {int(ln.split()[0]) for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()} if lp.exists() else set()
            r = 1.0 + 2.0 * max((w[c] for c in cls), default=0.0)
            n = int(r) + (1 if rng.random() < r - int(r) else 0)
            lines += [img] * n
        status(a.out, f"{tag}: {len(base)} frame -> {len(lines)} lượt mỗi epoch; trọng số lớp "
                      f"{dict(zip(names, [round(x, 2) for x in w]))}")  # fmt: skip
    (a.out / f"{tag}.txt").write_text("\n".join(lines), encoding="utf-8")
    y = a.out / f"{tag}.yaml"
    y.write_text(f"train: {(a.out / f'{tag}.txt').as_posix()}\nval: {val}\nnames:\n"
                 + "\n".join(f"  {i}: {n}" for i, n in enumerate(names)) + "\n", encoding="utf-8")  # fmt: skip
    return y


def train(a, tag: str) -> None:
    from finetune_yoloe import build
    from ultralytics.models.yolo.yoloe import YOLOEPETrainer

    t0 = time.time()
    model = build(a.weights)
    extra = {"freeze": BACKBONE_LAYERS} if "freeze" in tag else {}
    epochs = (2 if a.smoke else 13) if tag == "epochs13" else a.epochs
    model.train(data=str(a.out / f"{tag}.yaml"), imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device,
                optimizer="AdamW", warmup_bias_lr=0.0, momentum=0.9, weight_decay=0.025, lr0=2e-4, lrf=0.1,
                cos_lr=True, epochs=epochs, close_mosaic=min(2, epochs), val=False, seed=0,
                trainer=YOLOEPETrainer, project=str(a.out / "runs"), name=tag, exist_ok=True, plots=False,
                **extra)  # fmt: skip
    status(a.out, f"{tag}: train xong sau {(time.time() - t0) / 60:.1f} phút")


def evaluate(a, tag: str, names: list[str]) -> None:
    from ultralytics import YOLOE

    m = YOLOE(str(a.out / "runs" / tag / "weights" / "last.pt")).val(
        data=str(a.out / f"{tag}.yaml"), imgsz=a.imgsz, batch=8, device=a.device, task="detect", workers=a.workers,
        plots=False, project=str(a.out / "val_runs"), name=tag, exist_ok=True)  # fmt: skip
    b = m.box
    per = {names[int(c)]: {"ap50": round(float(b.ap50[i]), 4), "ap": round(float(b.ap[i]), 4),
                           "p": round(float(b.p[i]), 4), "r": round(float(b.r[i]), 4)}
           for i, c in enumerate(b.ap_class_index)}  # fmt: skip
    res = {"mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4), "per_class": per}
    (a.out / f"{tag}.metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    status(a.out, f"{tag}: val mAP50 {res['mAP50']}  mAP50-95 {res['mAP50_95']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--set", required=True, type=Path, help="danh sách frame đã gán nhãn (sets/<tag>.txt của al_sim.py)")
    ap.add_argument("--metrics", required=True, type=Path, help="metrics/<tag>.json của al_sim.py trên cùng tập (mốc so sánh)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--variants", nargs="+", default=list(DEFAULT), choices=VARIANTS)
    ap.add_argument("--weights", default="yoloe-26l-seg.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N frame đầu (chạy thử)")
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="chạy thử: 64 frame, 1 epoch, 64 ảnh val")
    ap.add_argument("--step", choices=["train", "eval"], default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tag", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.smoke:
        a.limit, a.val_limit, a.epochs = 64, 64, 1
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    names, val = setup(a)
    if a.step == "train":
        return train(a, a.tag)
    if a.step == "eval":
        return evaluate(a, a.tag, names)
    base = json.loads(a.metrics.read_text(encoding="utf-8"))
    rows = [("fine-tune toàn mạng (mốc, từ al_sim)", base)]
    for tag in VARIANTS:
        mf = a.out / f"{tag}.metrics.json"
        if not mf.exists() and tag not in a.variants:
            continue
        if not mf.exists():
            build_set(a, tag, names, val)
            status(a.out, f"{tag}: train")
            for step in ("train", "eval"):
                r = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--step", step, "--tag", tag])
                if r.returncode != 0:
                    status(a.out, f"{tag}: bước {step} LỖI (mã {r.returncode})")
                    raise SystemExit(1)
        rows.append((tag, json.loads(mf.read_text(encoding="utf-8"))))
        weak = sorted(names, key=lambda n: base["per_class"].get(n, {}).get("ap50", 0))[:4]
        md = ["# Transfer learning nhẹ trên cùng tập frame đã gán nhãn", "",
              "| Cách train | mAP50 | mAP50-95 | " + " | ".join(f"AP50 {n}" for n in weak) + " |", "|---|---|---|" + "---|" * len(weak)]  # fmt: skip
        for name, m in rows:
            md.append(f"| {name} | {m['mAP50']:.3f} | {m['mAP50_95']:.3f} | "
                      + " | ".join(f"{m['per_class'].get(n, {}).get('ap50', 0):.3f}" for n in weak) + " |")  # fmt: skip
        (a.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        (a.out / "summary.json").write_text(json.dumps(dict(rows), indent=1, ensure_ascii=False), encoding="utf-8")
    status(a.out, "===== XONG =====")


if __name__ == "__main__":
    main()
