"""Thử trên miền mới (KITTI, bản YOLO của Ultralytics: 5.985 ảnh train / 1.496 ảnh val, 8 lớp, tự tải 390 MB).

    python tools2d/kitti_exp.py --out <...>/results/kitti --nu full=<full.pt> weak8000rep=<...pt> random8000=<...pt>

    cross   không train: chấm YOLOE gốc (zero-shot) và các mô hình đã học nuImages (--nu) trên KITTI val, chỉ trên 3 lớp
            chung (car = car + van của KITTI, truck, pedestrian = pedestrian + person_sitting) -> đo mức tụt khi đổi miền
    adapt   thích nghi với ít nhãn KITTI (8 lớp gốc của KITTI): fine-tune trên 500 / 2.000 frame ngẫu nhiên, khởi đầu từ
            YOLOE gốc (base) hoặc từ mô hình nuImages đầu tiên trong --nu (nu); thêm mốc base trên toàn bộ train
            Khởi đầu "nu": nạp trọng số gốc rồi đè các tầng trùng kích thước của mô hình nuImages (backbone, neck, nhánh
            box); lớp phân loại cuối vẫn khởi tạo từ text embedding tên lớp KITTI như base.

Ghi <out>/kitti.yaml (đường dẫn tuyệt đối, dùng được cho al_sim.py), cross.json, adapt.json, summary.md, kitti.status.
Mỗi bước chạy trong tiến trình riêng; chạy lại được.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

NU_NAMES = ["car", "truck", "bus", "trailer", "construction vehicle", "pedestrian", "bicycle", "motorcycle",
            "traffic cone", "barrier"]  # fmt: skip
COMMON = {0: 0, 1: 0, 2: 1, 3: 5, 4: 5}  # lớp KITTI -> lớp nuImages; lớp khác của KITTI bị bỏ
COMMON_IDS = [0, 1, 5]


def status(out: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(out / "kitti.status", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def prepare(out: Path) -> dict:
    """Tải KITTI nếu chưa có; ghi kitti.yaml đường dẫn tuyệt đối và bản val 3 lớp chung (nhãn theo chỉ số nuImages)."""
    info = out / "prepare.json"
    if info.exists():
        return json.loads(info.read_text(encoding="utf-8"))
    from ultralytics.data.utils import check_det_dataset

    d = check_det_dataset("kitti.yaml")
    root, train, val = Path(d["path"]), Path(d["train"]), Path(d["val"])
    names = [d["names"][i] for i in sorted(d["names"])]
    y = out / "kitti.yaml"
    y.write_text(f"path: {root.as_posix()}\ntrain: {os.path.relpath(train, root).replace(os.sep, '/')}\n"
                 f"val: {os.path.relpath(val, root).replace(os.sep, '/')}\nnames:\n"
                 + "\n".join(f"  {i}: {n.replace('_', ' ')}" for i, n in enumerate(names)) + "\n", encoding="utf-8")  # fmt: skip
    ci, cl = out / "common" / "images" / "val", out / "common" / "labels" / "val"
    ci.mkdir(parents=True, exist_ok=True)
    cl.mkdir(parents=True, exist_ok=True)
    lab_val = val.parent.parent / "labels" / val.name
    n = 0
    for p in sorted(val.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        dst = ci / p.name
        if not dst.exists():
            try:
                os.link(p, dst)
            except OSError:
                shutil.copy2(p, dst)
        lp = lab_val / f"{p.stem}.txt"
        rows = [ln.split() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()] if lp.exists() else []
        (cl / f"{p.stem}.txt").write_text(
            "\n".join(" ".join([str(COMMON[int(r[0])]), *r[1:]]) for r in rows if int(r[0]) in COMMON), encoding="utf-8")  # fmt: skip
        n += 1
    cy = out / "kitti_common.yaml"
    cy.write_text(f"path: {(out / 'common').as_posix()}\ntrain: images/val\nval: images/val\nnames:\n"
                  + "\n".join(f"  {i}: {n_}" for i, n_ in enumerate(NU_NAMES)) + "\n", encoding="utf-8")  # fmt: skip
    res = {"yaml": str(y), "common_yaml": str(cy), "train": str(train), "val": str(val), "names": names, "val_images": n,
           "train_images": sum(1 for p in train.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))}  # fmt: skip
    info.write_text(json.dumps(res, indent=1), encoding="utf-8")
    status(out, f"KITTI: {res['train_images']} train / {n} val tại {root}")
    return res


def box_metrics(m, names: list[str], only: list[int] | None = None) -> dict:
    b = m.box
    per = {names[int(c)]: {"ap50": round(float(b.ap50[i]), 4), "ap": round(float(b.ap[i]), 4),
                           "p": round(float(b.p[i]), 4), "r": round(float(b.r[i]), 4)}
           for i, c in enumerate(b.ap_class_index) if only is None or int(c) in only}  # fmt: skip
    k = max(len(per), 1)
    return {"mAP50": round(sum(v["ap50"] for v in per.values()) / k, 4),
            "mAP50_95": round(sum(v["ap"] for v in per.values()) / k, 4), "per_class": per}  # fmt: skip


def step_cross(a, prep: dict, tag: str) -> None:
    from finetune_yoloe import build
    from ultralytics import YOLOE

    if tag == "zero-shot":
        model = build(a.weights)
        model.set_classes(NU_NAMES, model.get_text_pe(NU_NAMES))
    else:
        model = YOLOE(dict(a.nu)[tag])
    m = model.val(data=prep["common_yaml"], imgsz=a.imgsz, batch=8, device=a.device, task="detect", workers=a.workers,
                  plots=False, classes=COMMON_IDS, project=str(a.out / "val_runs"), name=f"cross-{tag}", exist_ok=True)  # fmt: skip
    (a.out / f"cross-{tag}.json").write_text(json.dumps(box_metrics(m, NU_NAMES, COMMON_IDS), indent=1), encoding="utf-8")


def adapt_runs(a, prep: dict) -> list[tuple[str, str, int]]:
    """(tag, khởi đầu, số frame; 0 = toàn bộ train)."""
    runs = [(f"{init}-{n}", init, n) for n in a.sizes for init in (("base", "nu") if a.nu else ("base",))]
    return runs + ([("base-all", "base", 0)] if not a.smoke else [])


def step_train(a, prep: dict, tag: str) -> None:
    from finetune_yoloe import build
    from ultralytics.models.yolo.yoloe import YOLOEPETrainer

    _, init, n = next(r for r in adapt_runs(a, prep) if r[0] == tag)
    imgs = sorted(str(p) for p in Path(prep["train"]).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if n:
        imgs = sorted(random.Random(a.seed).sample(imgs, n))  # cùng một mẫu cho base và nu
    (a.out / f"{tag}.txt").write_text("\n".join(imgs), encoding="utf-8")
    names = "\n".join(f"  {i}: {x.replace('_', ' ')}" for i, x in enumerate(prep["names"]))
    y = a.out / f"{tag}.yaml"
    y.write_text(f"train: {(a.out / f'{tag}.txt').as_posix()}\nval: {Path(prep['val']).as_posix()}\nnames:\n{names}\n", encoding="utf-8")
    model = build(a.weights)
    if init == "nu":
        model.load(a.nu[0][1])  # đè các tầng trùng tên + kích thước của mô hình nuImages lên trọng số gốc
    t0 = time.time()
    model.train(data=str(y), imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device, optimizer="AdamW",
                warmup_bias_lr=0.0, momentum=0.9, weight_decay=0.025, lr0=2e-4, lrf=0.1, cos_lr=True, epochs=a.epochs,
                close_mosaic=min(2, a.epochs), val=False, seed=a.seed, trainer=YOLOEPETrainer,
                project=str(a.out / "runs"), name=tag, exist_ok=True, plots=False)  # fmt: skip
    status(a.out, f"{tag}: train {len(imgs)} frame x {a.epochs} epoch xong sau {(time.time() - t0) / 60:.1f} phút")


def step_eval(a, prep: dict, tag: str) -> None:
    from finetune_yoloe import build
    from ultralytics import YOLOE

    names = [x.replace("_", " ") for x in prep["names"]]
    if tag == "zero-shot":
        model = build(a.weights)
        model.set_classes(names, model.get_text_pe(names))
    else:
        model = YOLOE(str(a.out / "runs" / tag / "weights" / "last.pt"))
    m = model.val(data=prep["yaml"], imgsz=a.imgsz, batch=8, device=a.device, task="detect", workers=a.workers,
                  plots=False, project=str(a.out / "val_runs"), name=f"adapt-{tag}", exist_ok=True)  # fmt: skip
    res = box_metrics(m, names)
    (a.out / f"adapt-{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    status(a.out, f"{tag}: KITTI val mAP50 {res['mAP50']}  mAP50-95 {res['mAP50_95']}")


def sub(a, step: str, tag: str) -> None:
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--step", step, "--tag", tag])
    if r.returncode != 0:
        status(a.out, f"{tag}: bước {step} LỖI (mã {r.returncode})")
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--nu", nargs="*", default=[], help="tên=đường dẫn .pt của mô hình đã học nuImages; cái đầu dùng cho khởi đầu nu")
    ap.add_argument("--weights", default="yoloe-26l-seg.pt")
    ap.add_argument("--parts", nargs="+", default=["cross", "adapt"], choices=["prepare", "cross", "adapt"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[500, 2000])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="chạy thử: 48 frame, 1 epoch")
    ap.add_argument("--step", choices=["cross", "train", "eval"], default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tag", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.nu = [tuple(x.split("=", 1)) for x in a.nu]
    if a.smoke:
        a.sizes, a.epochs = [48], 1
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    prep = prepare(a.out)
    if a.step:
        return {"cross": step_cross, "train": step_train, "eval": step_eval}[a.step](a, prep, a.tag)

    md = ["# KITTI: đổi miền và thích nghi với ít nhãn", ""]
    if "cross" in a.parts:
        rows = {}
        for tag in ["zero-shot"] + [t for t, _ in a.nu]:
            f = a.out / f"cross-{tag}.json"
            if not f.exists():
                status(a.out, f"cross {tag}: chấm trên KITTI val (3 lớp chung)")
                sub(a, "cross", tag)
            rows[tag] = json.loads(f.read_text(encoding="utf-8"))
            status(a.out, f"cross {tag}: mAP50 3 lớp {rows[tag]['mAP50']}")
        (a.out / "cross.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        md += ["## Không train trên KITTI (3 lớp chung, AP50)", "", "| Mô hình | trung bình | car | truck | pedestrian |", "|---|---|---|---|---|"]
        for t, m in rows.items():
            md.append(f"| {t} | {m['mAP50']:.3f} | " + " | ".join(f"{m['per_class'].get(n, {}).get('ap50', 0):.3f}" for n in ("car", "truck", "pedestrian")) + " |")
        md.append("")
    if "adapt" in a.parts:
        rows = {}
        for tag in ["zero-shot"] + [r[0] for r in adapt_runs(a, prep)]:
            f = a.out / f"adapt-{tag}.json"
            if not f.exists():
                if tag != "zero-shot":
                    status(a.out, f"{tag}: train")
                    sub(a, "train", tag)
                sub(a, "eval", tag)
            rows[tag] = json.loads(f.read_text(encoding="utf-8"))
            (a.out / "adapt.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        names = [x.replace("_", " ") for x in prep["names"]]
        md += ["## Fine-tune trên KITTI (8 lớp KITTI, AP50 trên KITTI val)", "",
               "| Mô hình | mAP50 | mAP50-95 | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]  # fmt: skip
        for t, m in rows.items():
            md.append(f"| {t} | {m['mAP50']:.3f} | {m['mAP50_95']:.3f} | " + " | ".join(f"{m['per_class'].get(n, {}).get('ap50', 0):.3f}" for n in names) + " |")
    (a.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    status(a.out, "===== XONG =====")


if __name__ == "__main__":
    main()
