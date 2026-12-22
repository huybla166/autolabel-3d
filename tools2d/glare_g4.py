"""g4 = g3 (nuImages weak-r3 + pseudo KITTI/dashcam + 10k BDD train đêm) + ảnh đêm có ĐÈN/BIỂN SỐ LOÁ TỔNG HỢP
(synth_glare.render_glare: mỗi ảnh 1-3 xe, đốm sáng đặt ở vùng biển số, 20% ảnh ở chế độ mạnh). Theo gợi ý mentor:
mô hình phải học nhận xe qua dáng khi đèn/biển bị cháy sáng.

    python tools2d/glare_g4.py --g3 <results>/glare --gen <results>/generalize --night-dir D:/Data/bdd_night \
        --data <nuimages_yolo>/data.yaml --src-set <weak-r3.txt> --teacher weights/yoloe-26l-nuimages-full-1280.pt \
        --phan1 <results>/vn_label_phan1 --out <results>/glare_g4

Các bước: (1) render ảnh loá: chọn ngẫu nhiên n_glare ảnh ĐÊM (độ sáng trung bình < 90) trong BDD đêm + pseudo dashcam,
ghi bản sao có loá vào <out>/glare_imgs (nhãn copy nguyên); (2) train g4 từ teacher trên g3.txt + ảnh loá, cùng siêu tham
số g3; (3) chấm g4 trên kitti/nuimg/bdd (+ngày/đêm/mưa) như g3; (4) chấm full/g2/g3/g4 trên nhãn tay phan 1 (recall xe
ngược chiều); (5) ảnh view. Held-out nuScenes chạy bằng eval2d.py trong .cmd.
"""

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generalize import BDD4_CLS, STRONG_AUG, evaluate  # noqa: E402
from self_train import NU_NAMES, finetune_trainer, write_yaml  # noqa: E402


def status(out: Path, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with (out / "glare_g4.status").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def yolo_boxes(lab: Path, w: int, h: int) -> list:
    out = []
    if not lab.exists():
        return out
    for row in lab.read_text(encoding="utf-8").split("\n"):
        p = row.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
        out.append(
            [
                int((cx - bw / 2) * w),
                int((cy - bh / 2) * h),
                int((cx + bw / 2) * w),
                int((cy + bh / 2) * h),
                NU_NAMES[c],
            ]
        )
    return out


def label_of(img: Path) -> Path:
    s = str(img)
    for a, b in (("/images/", "/labels/"), ("\\images\\", "\\labels\\")):
        if a in s:
            return Path(s.replace(a, b, 1)).with_suffix(".txt")
    return img.with_suffix(".txt")


def render_set(a) -> list[str]:
    import cv2
    import numpy as np

    sys.path.insert(0, str(a.synth.parent))
    from synth_glare import blur_plates, render_glare

    lst = a.out / "glare.txt"
    if lst.exists():
        return [x for x in lst.read_text(encoding="utf-8").splitlines() if x.strip()]
    night = [x for x in (a.night_dir / "train.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    pseudo = sorted(
        str(p) for p in (a.gen / "runs_cfg" / "g2" / "pseudo" / "images" / "train").glob("*") if "__" in p.stem
    )  # dashcam, bỏ KITTI
    rng = random.Random(0)
    rng.shuffle(night)
    rng.shuffle(pseudo)
    cand = night[: int(a.n_glare * 0.7)] + pseudo  # pseudo lọc đêm bên dưới
    di, dl, rv = (
        a.out / "glare_imgs" / "images" / "train",
        a.out / "glare_imgs" / "labels" / "train",
        a.out / "glare_review",
    )
    for d in (di, dl, rv):
        d.mkdir(parents=True, exist_ok=True)
    nrng = np.random.default_rng(0)
    out, n_strong = [], 0
    for k, src in enumerate(cand):
        if len(out) >= a.n_glare:
            break
        img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
        if (
            img is None or img.mean() >= 90 or float(np.median(img)) >= 60
        ):  # chỉ ảnh đêm (KITTI rợp bóng cây vẫn có median cao)
            continue
        h, w = img.shape[:2]
        boxes = yolo_boxes(label_of(Path(src)), w, h)
        if not boxes:
            continue
        strong = nrng.random() < 0.2
        g = render_glare(img, boxes, nrng, strong=strong)
        if g is img:
            continue
        stem = f"glare_{Path(src).stem}"
        cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(di / f"{stem}.jpg"))
        shutil.copyfile(label_of(Path(src)), dl / f"{stem}.txt")
        out.append(str(di / f"{stem}.jpg"))
        n_strong += strong
        if len(out) <= 24:  # ảnh duyệt cho Kiên: che biển số
            cv2.imencode(".jpg", np.hstack([blur_plates(img, boxes), blur_plates(g, boxes)]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(
                str(rv / f"{len(out):02d}_{'strong' if strong else 'normal'}.jpg"))  # fmt: skip
        if k % 500 == 0:
            status(a.out, f"render loá {len(out)}/{a.n_glare}")
    lst.write_text("\n".join(out), encoding="utf-8")
    (a.out / "glare.info.json").write_text(json.dumps({"n": len(out), "strong": n_strong}), encoding="utf-8")
    status(a.out, f"ảnh loá tổng hợp: {len(out)} (mạnh {n_strong})")
    return out


# ---------- train / dự đoán (tiến trình riêng) ----------
def step_train(a) -> None:
    from ultralytics import YOLOE

    t0 = time.time()
    YOLOE(str(a.teacher)).train(
        data=str(a.out / "g4.yaml"), imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device,
        optimizer="AdamW", warmup_bias_lr=0.0, momentum=0.9, weight_decay=0.025, lr0=2e-4, lrf=0.1, cos_lr=True,
        epochs=a.epochs, close_mosaic=min(2, a.epochs), val=False, seed=0, trainer=finetune_trainer(),
        project=str(a.out / "runs"), name="g4", exist_ok=True, plots=False, **STRONG_AUG)  # fmt: skip
    (a.out / "runs" / "g4" / "TRAIN_MIN").write_text(f"{(time.time() - t0) / 60:.1f}", encoding="utf-8")


def weights_of(a, tag: str) -> Path:
    return {"full": a.teacher, "g2": HERE.parent / "weights" / "yoloe-26l-multidomain-1280.pt",  # = g2 đã đưa vào repo
            "g3": a.g3 / "runs" / "g3" / "weights" / "last.pt", "g4": a.out / "runs" / "g4" / "weights" / "last.pt"}[tag]  # fmt: skip


def step_predict(a, set_name: str, tag: str) -> None:
    from ultralytics import YOLOE

    if set_name == "phan1":
        paths = sorted(str(p) for p in (a.phan1 / "kf").glob("*.jpg"))
        src = a.out / "preds" / f"{tag}__phan1.txt"
        src.write_text("\n".join(paths), encoding="utf-8")
    else:
        images = json.loads((a.gen / "sets" / f"{set_name}.json").read_text(encoding="utf-8"))["images"]
        src = a.out / "preds" / f"{tag}__{set_name}.txt"
        src.write_text("\n".join(images.values()), encoding="utf-8")
    model = YOLOE(str(weights_of(a, tag)))
    out = {}
    for r in model.predict(
        str(src), imgsz=a.imgsz, conf=0.01, batch=16, device=a.device, half=True, verbose=False, stream=True
    ):
        b = r.boxes
        xy = b.xyxy if set_name == "phan1" else b.xyxyn
        out[Path(r.path).stem] = [
            [*[round(v, 5) for v in q], round(s, 4), int(c)]
            for q, s, c in zip(xy.tolist(), b.conf.tolist(), b.cls.tolist())
        ]
    (a.out / "preds" / f"{tag}__{set_name}.json").write_text(json.dumps(out), encoding="utf-8")
    src.unlink()


def sub(a, step: str, set_name: str = "", tag: str = "") -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--step", step]
    cmd += (["--set", set_name] if set_name else []) + (["--tag", tag] if tag else [])
    if subprocess.run(cmd, check=False).returncode != 0:
        status(a.out, f"bước {step} {set_name} {tag} LỖI")
        raise SystemExit(1)


def scores(a, tag: str) -> dict:
    row = {}
    for s in ("kitti", "nuimg", "bdd", "view"):
        f = a.out / "preds" / f"{tag}__{s}.json"
        if not f.exists():
            sub(a, "predict", s, tag)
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
    status(a.out, f"{tag}: " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
    return row


# ---------- phan 1 (nhãn tay) ----------
def iou(p, q):
    iw, ih = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i)


def phan1_table(a, tags: list[str]) -> list[dict]:
    labels = json.loads((a.phan1 / "labels_phan1.json").read_text(encoding="utf-8"))
    oncoming = json.loads((a.phan1 / "onc_phan1.json").read_text(encoding="utf-8"))
    rows = []
    for tag in tags:
        f = a.out / "preds" / f"{tag}__phan1.json"
        if not f.exists():
            sub(a, "predict", "phan1", tag)
        pred_all = json.loads(f.read_text(encoding="utf-8"))
        r = {"model": tag}
        for th in (0.30, 0.10, 0.05):
            n_all = n_onc = ok_all = ok_onc = fp = 0
            for k, boxes in labels.items():
                gts = [g for g in boxes if g[4] != "ignore"]
                ign = [g for g in boxes if g[4] == "ignore"]
                preds = [
                    [*b[:4], NU_NAMES[b[5]], b[4]]
                    for b in pred_all.get(f"{int(k):05d}", [])
                    if b[4] >= th and NU_NAMES[b[5]] not in ("barrier", "traffic cone")
                ]
                for g in gts:
                    onc = any(iou(g, o) > 0.9 for o in oncoming.get(k, []))
                    hit = any(iou(b, g) >= 0.5 and b[4] == g[4] for b in preds)
                    n_all += 1
                    ok_all += hit
                    if onc:
                        n_onc += 1
                        ok_onc += hit
                for b in preds:
                    if not any(iou(b, g) >= 0.5 for g in gts) and not any(iou(b, g) > 0.3 for g in ign):
                        fp += 1
            r[f"all@{th:.2f}"], r[f"onc@{th:.2f}"], r[f"fp@{th:.2f}"] = (
                ok_all / max(1, n_all),
                ok_onc / max(1, n_onc),
                fp,
            )
            r["n_all"], r["n_onc"] = n_all, n_onc
        rows.append(r)
        status(
            a.out,
            f"phan1 {tag}: "
            + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items() if k != "model"),
        )
    return rows


def draw_view(a) -> None:
    import cv2
    import numpy as np

    vd = a.out / "view"
    vd.mkdir(exist_ok=True)
    images = json.loads((a.gen / "sets" / "view.json").read_text(encoding="utf-8"))["images"]
    p = json.loads((a.out / "preds" / "g4__view.json").read_text(encoding="utf-8"))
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
        cv2.imencode(".jpg", img)[1].tofile(str(vd / f"{stem}_g4.jpg"))


def write_md(a, g4: dict | None, g3: dict | None, p1: list[dict], info: dict) -> None:
    md = ["# g4: đèn/biển số loá tổng hợp", ""]
    if g4:
        md += ["## AP50 các tập (g3 → g4)", "", "| tập | g3 | g4 |", "|---|---|---|"]
        md += [f"| {k} | {(g3 or {}).get(k, float('nan')):.3f} | {v:.3f} |" for k, v in g4.items()]
    if p1:
        cols = [c for c in p1[0] if c not in ("model", "n_all", "n_onc")]
        md += ["", f"## Phan 1 nhãn tay (video để riêng): {p1[0]['n_all']} xe, {p1[0]['n_onc']} xe ngược chiều loá", "",
               "| mô hình | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]  # fmt: skip
        md += [
            "| "
            + r["model"]
            + " | "
            + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols)
            + " |"
            for r in p1
        ]
    md += ["", "## Train g4", "", "```", json.dumps(info, indent=1, ensure_ascii=False), "```", ""]
    (a.out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (a.out / "summary.json").write_text(
        json.dumps({"g4": g4, "g3": g3, "phan1": p1, "train": info}, indent=1, ensure_ascii=False), encoding="utf-8"
    )


def run(a) -> None:
    glare = render_set(a)
    info_f = a.out / "g4.train.json"
    if not (a.out / "runs" / "g4" / "TRAIN_MIN").exists():
        base = [
            x for x in (a.g3 / "g3.txt").read_text(encoding="utf-8").splitlines() if x.strip()
        ]  # splitlines: đường dẫn có dấu cách
        if a.smoke:
            base, glare = base[:48], glare[:24]
        train = base + glare
        (a.out / "g4.txt").write_text("\n".join(train), encoding="utf-8")
        write_yaml(a.out / "g4.yaml", (a.out / "g4.txt").as_posix(), a.src_val)
        info = {
            "g3_base": len(base),
            "glare_synth": len(glare),
            "aug": STRONG_AUG,
            "glare": json.loads((a.out / "glare.info.json").read_text()),
        }
        status(a.out, f"g4: train {len(train)} ảnh x {a.epochs} epoch {info}")
        sub(a, "train")
        info["train_min"] = float((a.out / "runs" / "g4" / "TRAIN_MIN").read_text())
        info_f.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        status(a.out, f"g4: train xong sau {info['train_min']} phút")
    if a.smoke:
        sub(a, "predict", "phan1", "g4")
        status(a.out, "===== XONG (smoke) =====")
        return
    info = json.loads(info_f.read_text(encoding="utf-8")) if info_f.exists() else {}
    sf = a.g3 / "summary.json"
    g3 = json.loads(sf.read_text(encoding="utf-8")).get("g3") if sf.exists() else None
    g4 = scores(a, "g4")
    p1 = phan1_table(a, ["full", "g2", "g3", "g4"])
    draw_view(a)
    write_md(a, g4, g3, p1, info)
    status(a.out, "===== XONG =====")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--g3", required=True, type=Path, help="thư mục kết quả glare_exp.py (g3.txt, runs/g3, summary.json)"
    )
    ap.add_argument("--gen", required=True, type=Path)
    ap.add_argument("--night-dir", type=Path, default=Path("D:/Data/bdd_night"))
    ap.add_argument("--n-glare", type=int, default=4000)
    ap.add_argument("--synth", type=Path, default=HERE / "synth_glare.py")
    ap.add_argument("--data", required=True)
    ap.add_argument("--src-set", required=True, type=Path)
    ap.add_argument("--teacher", required=True, type=Path)
    ap.add_argument("--phan1", required=True, type=Path, help="thư mục kf/, labels_phan1.json, onc_phan1.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--step", choices=["train", "predict"], default=None, help=argparse.SUPPRESS)
    ap.add_argument("--set", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tag", default="g4", help=argparse.SUPPRESS)
    a = ap.parse_args()
    from ultralytics.utils import YAML

    a.out, a.g3, a.gen, a.phan1 = a.out.resolve(), a.g3.resolve(), a.gen.resolve(), a.phan1.resolve()
    (a.out / "preds").mkdir(parents=True, exist_ok=True)
    a.teacher = a.teacher.resolve()
    d = YAML.load(a.data)
    a.src_val = (Path(d.get("path") or Path(a.data).parent) / d["val"]).as_posix()
    if a.smoke:
        a.epochs, a.n_glare = 1, 24
    if a.step == "train":
        return step_train(a)
    if a.step == "predict":
        return step_predict(a, a.set, a.tag)
    run(a)


if __name__ == "__main__":
    main()
