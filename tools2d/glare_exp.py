"""Xe đi ngược chiều bị chói đèn pha ban đêm: đo riêng trường hợp này và train bản g3 có thêm ảnh đêm có nhãn thật.

    python tools2d/glare_exp.py --gen <results>/generalize --zip <archive.zip của BDD100K> --night-dir D:/Data/bdd_night \
        --data D:/Data/nuimages_yolo/data.yaml --src-set <al_sim>/sets/weak-r3.txt \
        --teacher weights/yoloe-26l-nuimages-full-1280.pt --out <results>/glare

Đo "box chói": trên BDD100K val ban đêm, box GT (car / truck / bus / motorcycle / bicycle) có ≥ 3% điểm ảnh gần bão hoà
(xám ≥ 240), tức đèn pha / đèn hậu loé chiếm một phần box: thường là xe ngược chiều bật đèn hoặc xe ngay trước bị loá.
Recall = tỉ lệ box GT có dự đoán cùng lớp, IoU ≥ 0,5, điểm ≥ ngưỡng (0,30 = ngưỡng giữ box của sản phẩm; 0,10).
So với box không chói cùng đêm để biết chói làm hụt bao nhiêu.

g3 = công thức của g2 (bản Đa miền: 8.000 frame nuImages + nhãn giả KITTI / dashcam, tăng cường scale / độ sáng)
+ N ảnh BDD100K **train** ban đêm có nhãn thật (không đụng BDD val). Vì có dùng BDD train, BDD val không còn là miền
chưa thấy với g3: thước đo chính của g3 là box chói ban đêm + held-out nuScenes (tools2d/eval2d.py) + dashcam Việt Nam.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from generalize import BDD4_CLS, STRONG_AUG, bdd_convert, evaluate, fuse_fill  # noqa: E402, F401
from self_train import NU_NAMES, finetune_trainer, iou, write_yaml  # noqa: E402

VEH = [0, 1, 2, 6, 7]  # car, truck, bus, bicycle, motorcycle
SAT, GLARE_FRAC, MIN_H = 240, 0.03, 24


def status(out: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(out / "glare.status", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------- đo ----------
def glare_boxes(a, bdd: dict) -> dict:
    """{stem: [(i_box, glare: bool)]} cho box xe của ảnh đêm BDD val (đọc ảnh một lần, lưu cache)."""
    f = a.out / "glare_gt.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    import cv2
    import numpy as np

    res = {}
    for stem, path in bdd["images"].items():
        if bdd["attrs"][stem]["timeofday"] != "night":
            continue
        g = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        lst = []
        for i, b in enumerate(bdd["labels"][stem]):
            if int(b[4]) not in VEH:
                continue
            x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(b[2] * w) + 1, int(b[3] * h) + 1
            if y2 - y1 < MIN_H:
                continue
            crop = g[max(0, y1) : y2, max(0, x1) : x2]
            if crop.size:
                lst.append([i, bool((crop >= SAT).mean() >= GLARE_FRAC)])
        res[stem] = lst
    f.write_text(json.dumps(res), encoding="utf-8")
    return res


def recall_at(preds: dict, bdd: dict, gl: dict, glare: bool, thr: float) -> tuple[float, int]:
    hit = n = 0
    for stem, lst in gl.items():
        p = [q for q in preds.get(stem, []) if q[4] >= thr]
        for i, is_g in lst:
            if is_g != glare:
                continue
            g = bdd["labels"][stem][i]
            n += 1
            hit += any(int(q[5]) == int(g[4]) and iou(q, g) >= 0.5 for q in p)
    return (round(hit / n, 4) if n else 0.0), n


def glare_table(a, tags: list[str]) -> list[dict]:
    bdd = json.loads((a.gen / "sets" / "bdd.json").read_text(encoding="utf-8"))
    gl = glare_boxes(a, bdd)
    night = list(gl)
    rows = []
    for tag in tags:
        src_tag = "full" if tag == "full+zeroshot" else tag
        pf = next(
            (
                p
                for p in (a.out / "preds" / f"{src_tag}__bdd.json", a.gen / "preds" / f"{src_tag}__bdd.json")
                if p.exists()
            ),
            None,
        )
        if pf is None:
            continue
        pr = json.loads(pf.read_text(encoding="utf-8"))
        if tag == "full+zeroshot":
            pr = fuse_fill(pr, json.loads((a.gen / "preds" / "zeroshot__bdd.json").read_text(encoding="utf-8")), 0.3)
        r = {"model": tag}
        for g, name in ((True, "chói"), (False, "không chói")):
            for thr in (0.30, 0.10):
                v, n = recall_at(pr, bdd, gl, g, thr)
                r[f"{name}@{thr:.2f}"] = v
                r[f"n_{name}"] = n
        r["AP50 đêm 6 lớp"] = evaluate(pr, bdd["labels"], bdd["classes"], night)["mAP50"]
        rows.append(r)
        status(a.out, f"chói {tag}: " + "  ".join(f"{k} {v}" for k, v in r.items() if k != "model"))
    return rows


# ---------- dữ liệu BDD train ban đêm ----------
def prep_night(a) -> list[str]:
    lst = a.night_dir / "train.txt"
    if lst.exists():
        return lst.read_text(encoding="utf-8").split()
    with zipfile.ZipFile(a.zip) as z:
        names = z.namelist()
        lab = next(n for n in names if n.endswith("labels_images_train.json"))
        status(a.out, f"đọc {lab}")
        frames = [f for f in json.load(z.open(lab)) if (f.get("attributes") or {}).get("timeofday") == "night"]
        labels, _ = bdd_convert(frames)
        imgs = {Path(n).stem: n for n in names if "/100k/train/" in n.replace("\\", "/") and n.lower().endswith(".jpg")}
        stems = sorted(s for s, v in labels.items() if v and s in imgs)
        stems = sorted(random.Random(0).sample(stems, min(a.n_night, len(stems))))
        if a.smoke:
            stems = stems[:48]
        di, dl = a.night_dir / "images" / "train", a.night_dir / "labels" / "train"
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        out, cnt = [], Counter()
        for k, s in enumerate(stems):
            (di / f"{s}.jpg").write_bytes(z.read(imgs[s]))
            rows = []
            for x1, y1, x2, y2, c in labels[s]:
                x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
                if x2 > x1 and y2 > y1:
                    rows.append(f"{int(c)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
                    cnt[NU_NAMES[int(c)]] += 1
            (dl / f"{s}.txt").write_text("\n".join(rows), encoding="utf-8")
            out.append(str(di / f"{s}.jpg"))
            if k % 2000 == 0:
                status(a.out, f"giải nén ảnh đêm {k}/{len(stems)}")
    lst.write_text("\n".join(out), encoding="utf-8")
    (a.night_dir / "info.json").write_text(json.dumps({"night_frames_train": len(frames), "used": len(out), "boxes": dict(cnt)},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")  # fmt: skip
    status(a.out, f"BDD train đêm: {len(out)} ảnh, box {dict(cnt)}")
    return out


# ---------- train / dự đoán (tiến trình riêng) ----------
def step_train(a) -> None:
    from ultralytics import YOLOE

    t0 = time.time()
    YOLOE(str(a.teacher)).train(
        data=str(a.out / "g3.yaml"), imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device,
        optimizer="AdamW", warmup_bias_lr=0.0, momentum=0.9, weight_decay=0.025, lr0=2e-4, lrf=0.1, cos_lr=True,
        epochs=a.epochs, close_mosaic=min(2, a.epochs), val=False, seed=0, trainer=finetune_trainer(),
        project=str(a.out / "runs"), name="g3", exist_ok=True, plots=False, **STRONG_AUG)  # fmt: skip
    (a.out / "runs" / "g3" / "TRAIN_MIN").write_text(f"{(time.time() - t0) / 60:.1f}", encoding="utf-8")


def step_predict(a, set_name: str) -> None:
    from ultralytics import YOLOE

    images = json.loads((a.gen / "sets" / f"{set_name}.json").read_text(encoding="utf-8"))["images"]
    model = YOLOE(str(a.out / "runs" / "g3" / "weights" / "last.pt"))
    src = a.out / "preds" / f"g3__{set_name}.txt"
    src.write_text("\n".join(images.values()), encoding="utf-8")
    out = {}
    for r in model.predict(
        str(src), imgsz=a.imgsz, conf=0.01, batch=16, device=a.device, half=True, verbose=False, stream=True
    ):
        b = r.boxes
        out[Path(r.path).stem] = [[*[round(v, 5) for v in xy], round(s, 4), int(c)]
                                  for xy, s, c in zip(b.xyxyn.tolist(), b.conf.tolist(), b.cls.tolist())]  # fmt: skip
    (a.out / "preds" / f"g3__{set_name}.json").write_text(json.dumps(out), encoding="utf-8")
    src.unlink()


def sub(a, step: str, set_name: str = "") -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--step", step] + (
        ["--set", set_name] if set_name else []
    )
    if subprocess.run(cmd, check=False).returncode != 0:
        status(a.out, f"bước {step} {set_name} LỖI")
        raise SystemExit(1)


def scores_g3(a) -> dict:
    row = {}
    for s in ("kitti", "nuimg", "bdd", "view"):
        f = a.out / "preds" / f"g3__{s}.json"
        if not f.exists():
            sub(a, "predict", s)
        if s == "view":
            continue
        d = json.loads((a.gen / "sets" / f"{s}.json").read_text(encoding="utf-8"))
        p = json.loads(f.read_text(encoding="utf-8"))
        row[s] = evaluate(p, d["labels"], d["classes"])["mAP50"]
        if s == "bdd":
            at = d["attrs"]
            row["bdd4"] = evaluate(p, d["labels"], BDD4_CLS)["mAP50"]
            for name, key, val in (
                ("bdd_day", "timeofday", "daytime"),
                ("bdd_night", "timeofday", "night"),
                ("bdd_rain", "weather", "rainy"),
            ):
                row[name] = evaluate(p, d["labels"], d["classes"], [k for k in d["labels"] if at[k][key] == val])[
                    "mAP50"
                ]
    status(a.out, "g3: " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
    return row


def draw_view(a) -> None:
    import cv2
    import numpy as np

    vd = a.out / "view"
    vd.mkdir(exist_ok=True)
    images = json.loads((a.gen / "sets" / "view.json").read_text(encoding="utf-8"))["images"]
    p = json.loads((a.out / "preds" / "g3__view.json").read_text(encoding="utf-8"))
    for stem, path in images.items():
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        for b in p.get(stem, []):
            if b[4] < 0.10:
                continue
            col = (60, 220, 60) if b[4] >= 0.30 else (0, 160, 255)
            p1, p2 = (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h))
            cv2.rectangle(img, p1, p2, col, 2)
            cv2.putText(
                img,
                f"{NU_NAMES[int(b[5])]} {b[4]:.2f}",
                (p1[0], max(14, p1[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                col,
                2,
            )
        cv2.imencode(".jpg", img)[1].tofile(str(vd / f"{stem}_g3.jpg"))


def write_md(a, rows: list[dict], g3: dict | None, info: dict) -> None:
    cols = ["chói@0.30", "chói@0.10", "không chói@0.30", "không chói@0.10", "AP50 đêm 6 lớp"]
    md = ["# Xe bị chói đèn ban đêm (BDD100K val, đêm)", "",
          f"Box chói: box xe có ≥ {GLARE_FRAC:.0%} điểm ảnh xám ≥ {SAT}, cao ≥ {MIN_H} px. Recall: cùng lớp, IoU ≥ 0,5.", "",
          "| Mô hình | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]  # fmt: skip
    for r in rows:
        md.append(f"| {r['model']} | " + " | ".join(f"{r.get(c, 0):.3f}" for c in cols) + " |")
    if rows:
        md += ["", f"Số box: chói {rows[0]['n_chói']}, không chói {rows[0]['n_không chói']} (trên ảnh đêm)."]
    if g3:
        md += ["", "## g3 trên các tập khác (AP50)", "", "```", json.dumps(g3, indent=1, ensure_ascii=False), "```"]
    md += ["", "## Train g3", "", "```", json.dumps(info, indent=1, ensure_ascii=False), "```", ""]
    (a.out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (a.out / "summary.json").write_text(
        json.dumps({"glare": rows, "g3": g3, "train": info}, indent=1, ensure_ascii=False), encoding="utf-8"
    )


def run(a) -> None:
    base = ["full", "zeroshot", "ctrl", "kitti_a", "dash_a", "g1", "g2", "full+zeroshot"]
    rows = glare_table(a, base)
    write_md(a, rows, None, {})
    if a.measure_only:
        status(a.out, "===== XONG (chỉ đo) =====")
        return
    night = prep_night(a)
    info_f = a.out / "g3.train.json"
    if not (a.out / "runs" / "g3" / "TRAIN_MIN").exists():
        src = [x for x in a.src_set.read_text(encoding="utf-8").split() if x]
        pseudo = sorted(str(p) for p in (a.gen / "runs_cfg" / "g2" / "pseudo" / "images" / "train").glob("*"))
        if a.smoke:
            src, pseudo = src[:48], pseudo[:48]
        train = src + pseudo + night
        (a.out / "g3.txt").write_text("\n".join(train), encoding="utf-8")
        write_yaml(a.out / "g3.yaml", (a.out / "g3.txt").as_posix(), a.src_val)
        info = {
            "nuimages": len(src),
            "pseudo_kitti_dashcam": len(pseudo),
            "bdd_train_night": len(night),
            "aug": STRONG_AUG,
        }
        status(a.out, f"g3: train {len(train)} ảnh x {a.epochs} epoch {info}")
        sub(a, "train")
        info["train_min"] = float((a.out / "runs" / "g3" / "TRAIN_MIN").read_text())
        info_f.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        status(a.out, f"g3: train xong sau {info['train_min']} phút")
    if a.smoke:
        sub(a, "predict", "view")
        status(a.out, "===== XONG (smoke) =====")
        return
    info = json.loads(info_f.read_text(encoding="utf-8")) if info_f.exists() else {}
    g3 = scores_g3(a)
    rows = glare_table(a, [*base, "g3"])
    draw_view(a)
    write_md(a, rows, g3, info)
    status(a.out, "===== XONG =====")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", required=True, type=Path, help="thư mục kết quả generalize.py (sets/, preds/, runs_cfg/)")
    ap.add_argument("--zip", type=Path, default=None, help="archive.zip BDD100K (bản Kaggle) để lấy ảnh train ban đêm")
    ap.add_argument("--night-dir", type=Path, default=Path("D:/Data/bdd_night"))
    ap.add_argument("--n-night", type=int, default=10000)
    ap.add_argument("--data", required=True)
    ap.add_argument("--src-set", required=True, type=Path)
    ap.add_argument("--teacher", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--measure-only", action="store_true", help="chỉ đo box chói cho các mô hình đã có")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--step", choices=["train", "predict"], default=None, help=argparse.SUPPRESS)
    ap.add_argument("--set", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    from ultralytics.utils import YAML

    a.out = a.out.resolve()
    (a.out / "preds").mkdir(parents=True, exist_ok=True)
    a.teacher = a.teacher.resolve()
    d = YAML.load(a.data)
    a.src_val = (Path(d.get("path") or Path(a.data).parent) / d["val"]).as_posix()
    if a.smoke:
        a.epochs, a.n_night = 1, 48
        a.night_dir = a.night_dir / "_smoke"
    if a.step == "train":
        return step_train(a)
    if a.step == "predict":
        return step_predict(a, a.set)
    run(a)


if __name__ == "__main__":
    main()
