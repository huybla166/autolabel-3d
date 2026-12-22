"""Domain adaptation không nhãn cho detector 2D (YOLOE-26L) bằng tự huấn luyện (self-training) với nhãn giả có lọc.

    # Thí nghiệm 1: nuImages (có nhãn) -> KITTI train (coi như không nhãn), chấm trên KITTI val 3 lớp chung
    python tools2d/self_train.py kitti --data D:/Data/nuimages_yolo/data.yaml --src-set <al_sim>/sets/weak-r3.txt \
        --kitti <results>/kitti --teacher weights/yoloe-26l-nuimages-full-1280.pt --out <results>/self_train

    # Thí nghiệm 2: đích là frame cắt từ video dashcam (không nhãn), xem định tính trên video để riêng
    python tools2d/self_train.py dashcam --data ... --src-set ... --videos <thư mục mp4> --holdout "phan 1" \
        --filter b --teacher weights/yoloe-26l-nuimages-full-1280.pt --out <results>/self_train_dashcam

Mỗi vòng: teacher dự đoán trên ảnh đích -> lọc nhãn giả -> train student TỪ TRỌNG SỐ TEACHER BAN ĐẦU (bản full) trên
(tập nuImages --src-set có nhãn thật) + (ảnh đích có ít nhất một nhãn giả), cùng tham số với tl_light.py (AdamW lr 2e-4,
cosine, 8 epoch, 1280 px, batch 4). Vòng sau: teacher = student vòng trước.

Bộ lọc nhãn giả:
    a   điểm >= --conf (0.5)
    b   a VÀ có box cùng lớp, IoU >= 0.5 của bản gốc zero-shot (yoloe-26l-seg.pt, prompt = tên 10 lớp, điểm >= --zs-conf)
    c   b + mỗi lớp không vượt quá 1.5 lần tỉ lệ của lớp đó trong nhãn giả vòng 1 của b (bỏ box điểm thấp nhất của lớp
        vượt trần). Vòng 1 của c trùng b theo định nghĩa nên dùng lại student vòng 1 của b
    d   a VÀ lớp gán bởi Optimal Transport (Sinkhorn, thư viện POT) giữa đặc trưng box đích và tâm lớp của box nguồn
        trùng lớp detector; đặc trưng = embedding của vùng cắt quanh box qua backbone teacher
    ctrl đối chứng: train thêm trên --src-set, không có nhãn giả (tách lợi ích của train thêm với lợi ích của nhãn giả)

Ảnh đích được hardlink vào <out>/<run>/pseudo/images/train để Ultralytics đọc nhãn giả ở .../labels/train (không bao giờ
đọc nhãn thật của KITTI train). Mỗi bước (predict / train / eval) chạy trong tiến trình riêng; chạy lại được.
Kết quả: <out>/summary.json, summary.md, self_train.status.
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
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

NU_NAMES = ["car", "truck", "bus", "trailer", "construction vehicle", "pedestrian", "bicycle", "motorcycle",
            "traffic cone", "barrier"]  # fmt: skip
COMMON_IDS = [0, 1, 5]  # car, truck, pedestrian: 3 lớp chung với KITTI (kitti_exp.py)
IMG_EXT = (".jpg", ".jpeg", ".png")
CLASS_CAP = 1.5


def status(out: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(out / "self_train.status", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


# ---------- lọc nhãn giả (thuần Python, có test) ----------
def filter_conf(preds: dict, conf: float) -> dict:
    """preds: {stem: [[x1, y1, x2, y2, score, cls], ...]} (toạ độ chuẩn hoá 0-1)."""
    return {k: [b for b in v if b[4] >= conf] for k, v in preds.items()}


def filter_agree(kept: dict, other: dict, min_iou: float = 0.5, other_conf: float = 0.1) -> dict:
    """Giữ box mà mô hình kia cũng thấy: cùng lớp, IoU >= min_iou, điểm của mô hình kia >= other_conf."""
    out = {}
    for k, boxes in kept.items():
        ref = [o for o in other.get(k, []) if o[4] >= other_conf]
        out[k] = [b for b in boxes if any(int(o[5]) == int(b[5]) and iou(b, o) >= min_iou for o in ref)]
    return out


def class_share(kept: dict) -> dict[int, float]:
    c = Counter(int(b[5]) for v in kept.values() for b in v)
    n = sum(c.values()) or 1
    return {k: v / n for k, v in c.items()}


def filter_class_cap(kept: dict, ref_share: dict[int, float], cap: float = CLASS_CAP) -> dict:
    """Mỗi lớp không vượt quá cap x tỉ lệ tham chiếu: bỏ dần box điểm thấp nhất của lớp vượt trần."""
    boxes = [(k, b) for k, v in kept.items() for b in v]
    for _ in range(20):
        n = len(boxes)
        cnt = Counter(int(b[5]) for _, b in boxes)
        over = {c: cnt[c] - int(cap * ref_share.get(c, 0.0) * n) for c in cnt}
        over = {c: d for c, d in over.items() if d > 0}
        if not over:
            break
        drop = set()
        for c, d in over.items():
            ranked = sorted((i for i, (_, b) in enumerate(boxes) if int(b[5]) == c), key=lambda i: boxes[i][1][4])
            drop.update(ranked[:d])
        boxes = [x for i, x in enumerate(boxes) if i not in drop]
    out: dict = {k: [] for k in kept}
    for k, b in boxes:
        out[k].append(b)
    return out


def sinkhorn_classes(feat_t, cls_t: list[int], centroids: dict[int, list[float]], reg: float = 0.05) -> list[int]:
    """Lớp theo kế hoạch vận chuyển OT giữa đặc trưng box đích (n x d) và tâm lớp nguồn. Biên phía lớp = tỉ lệ lớp
    của detector trên đích (OT phân lại box nào thuộc lớp nào, không đổi tỉ lệ lớp)."""
    import numpy as np
    import ot

    ids = sorted(centroids)
    c = np.asarray([centroids[i] for i in ids], dtype=np.float64)
    x = np.asarray(feat_t, dtype=np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
    c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
    cost = 1.0 - x @ c.T
    a = np.full(len(x), 1.0 / len(x))
    cnt = Counter(cls_t)
    b = np.asarray([cnt.get(i, 0) + 1.0 for i in ids], dtype=np.float64)
    plan = ot.sinkhorn(a, b / b.sum(), cost / (cost.max() + 1e-9), reg, numItermax=2000)
    return [ids[j] for j in plan.argmax(axis=1)]


# ---------- dữ liệu ----------
def list_images(d: Path) -> list[Path]:
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)


def write_yaml(path: Path, train: str, val: str) -> Path:
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NU_NAMES))
    path.write_text(f"train: {train}\nval: {val}\nnames:\n{names}\n", encoding="utf-8")
    return path


def write_pseudo(run: Path, targets: dict[str, Path], kept: dict) -> tuple[list[str], Counter]:
    """Hardlink ảnh đích có nhãn giả vào <run>/pseudo/images/train và ghi nhãn YOLO; trả danh sách ảnh và số box mỗi lớp."""
    root = run / "pseudo"
    if root.exists():
        shutil.rmtree(root)
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    imgs, cnt = [], Counter()
    for stem, boxes in sorted(kept.items()):
        if not boxes:
            continue
        src = targets[stem]
        dst = root / "images" / "train" / src.name
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        lines = []
        for x1, y1, x2, y2, _, c in boxes:
            lines.append(f"{int(c)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
            cnt[int(c)] += 1
        (root / "labels" / "train" / f"{src.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        imgs.append(str(dst))
    return imgs, cnt


# ---------- các bước nặng (tiến trình riêng) ----------
def load_model(a, tag: str):
    from finetune_yoloe import build
    from ultralytics import YOLOE

    if tag == "zeroshot":
        m = build(a.base)
        m.set_classes(NU_NAMES, m.get_text_pe(NU_NAMES))
        return m
    return YOLOE(str(a.teacher if tag == "teacher0" else a.out / "runs" / tag / "weights" / "last.pt"))


def step_predict(a, tag: str, targets: dict[str, Path]) -> None:
    """Dự đoán của mô hình `tag` trên mọi ảnh đích -> preds/<tag>.json (toạ độ chuẩn hoá)."""
    model = load_model(a, tag)
    src = a.out / "preds" / f"{tag}.txt"
    src.parent.mkdir(exist_ok=True)
    src.write_text("\n".join(str(p) for p in targets.values()), encoding="utf-8")  # nguồn .txt: xem ghi chú al_sim.py
    res = model.predict(str(src), imgsz=a.imgsz, conf=0.05, batch=16, device=a.device, half=str(a.device) != "cpu",
                        verbose=False, stream=True)  # fmt: skip
    out = {}
    for r in res:
        b = r.boxes
        out[Path(r.path).stem] = [[*[round(v, 5) for v in xy], round(s, 4), int(c)]
                                  for xy, s, c in zip(b.xyxyn.tolist(), b.conf.tolist(), b.cls.tolist())]  # fmt: skip
    if set(out) != set(targets):
        raise SystemExit(f"{tag}: dự đoán được {len(out)} / {len(targets)} ảnh")
    (a.out / "preds" / f"{tag}.json").write_text(json.dumps(out), encoding="utf-8")


def finetune_trainer():
    """YOLOEPETrainer dựng lại mô hình từ yaml rồi gộp text embedding vào đầu phân lớp: với checkpoint đã fine-tune (đầu
    phân lớp đã gộp và đã học) việc đó làm hỏng mô hình. Train tiếp từ checkpoint: dùng thẳng mô hình trong checkpoint
    (cùng cách với resume_trainer của finetune_yoloe.py)."""
    from copy import deepcopy

    from ultralytics.models.yolo.yoloe import YOLOEPETrainer

    class Trainer(YOLOEPETrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is None or isinstance(weights, (str, Path)):
                return super().get_model(cfg, weights, verbose)
            model = deepcopy(weights).float()
            for p in model.parameters():
                p.requires_grad_(True)
            if getattr(model, "criterion", 1) is None:
                del model.criterion
            model.train()
            return model

    return Trainer


def step_train(a, tag: str) -> None:
    from ultralytics import YOLOE

    t0 = time.time()
    model = YOLOE(str(a.teacher))
    model.train(data=str(a.out / "runs_cfg" / f"{tag}.yaml"), imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                device=a.device, optimizer="AdamW", warmup_bias_lr=0.0, momentum=0.9, weight_decay=0.025, lr0=2e-4,
                lrf=0.1, cos_lr=True, epochs=a.epochs, close_mosaic=min(2, a.epochs), val=False, seed=0,
                trainer=finetune_trainer(), project=str(a.out / "runs"), name=tag, exist_ok=True, plots=False)  # fmt: skip
    (a.out / "runs" / tag / "TRAIN_MIN").write_text(f"{(time.time() - t0) / 60:.1f}", encoding="utf-8")


def box_metrics(m, only: list[int] | None = None) -> dict:
    b = m.box
    per = {NU_NAMES[int(c)]: {"ap50": round(float(b.ap50[i]), 4), "ap": round(float(b.ap[i]), 4)}
           for i, c in enumerate(b.ap_class_index) if only is None or int(c) in only}  # fmt: skip
    k = max(len(per), 1)
    return {"mAP50": round(sum(v["ap50"] for v in per.values()) / k, 4),
            "mAP50_95": round(sum(v["ap"] for v in per.values()) / k, 4), "per_class": per}  # fmt: skip


def step_eval(a, tag: str) -> None:
    """KITTI val 3 lớp chung (nếu có --kitti) và nuImages val (--data) cho mô hình `tag`."""
    res = {}
    if a.kitti:
        prep = json.loads((a.kitti / "prepare.json").read_text(encoding="utf-8"))
        m = load_model(a, tag).val(data=prep["common_yaml"], imgsz=a.imgsz, batch=8, device=a.device, task="detect",
                                   workers=a.workers, plots=False, classes=COMMON_IDS,
                                   project=str(a.out / "val_runs"), name=f"kitti-{tag}", exist_ok=True)  # fmt: skip
        res["kitti"] = box_metrics(m, COMMON_IDS)
    if not a.no_source_eval:
        m = load_model(a, tag).val(data=str(a.src_val_yaml), imgsz=a.imgsz, batch=8, device=a.device, task="detect",
                                   workers=a.workers, plots=False, project=str(a.out / "val_runs"), name=f"src-{tag}",
                                   exist_ok=True)  # fmt: skip
        res["source"] = box_metrics(m)
    (a.out / "metrics" / f"{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def step_ot(a, tag: str, targets: dict[str, Path]) -> None:
    """Bộ lọc d: embedding của vùng cắt quanh box (backbone teacher), tâm lớp từ box nhãn thật của --src-set, Sinkhorn."""
    import cv2
    import numpy as np
    from ultralytics import YOLOE

    job = json.loads((a.out / "preds" / f"{tag}.ot_job.json").read_text(encoding="utf-8"))
    model = YOLOE(str(a.teacher))
    crop_dir = a.out / "ot_crops" / tag
    if crop_dir.exists():
        shutil.rmtree(crop_dir)
    crop_dir.mkdir(parents=True)

    def crops(items, prefix):  # items: (đường dẫn ảnh, [x1, y1, x2, y2] chuẩn hoá) -> file crop 96 px
        paths, cur, img = [], None, None
        for i, (p, bx) in enumerate(items):
            if p != cur:
                cur, img = p, cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            x1, y1, x2, y2 = int(bx[0] * w), int(bx[1] * h), int(bx[2] * w) + 1, int(bx[3] * h) + 1
            c = cv2.resize(img[max(0, y1) : y2, max(0, x1) : x2], (96, 96))
            f = crop_dir / f"{prefix}{i:07d}.jpg"
            cv2.imwrite(str(f), c)
            paths.append(str(f))
        return paths

    def embed(paths):
        lst = crop_dir / "list.txt"
        lst.write_text("\n".join(paths), encoding="utf-8")
        out = model.embed(str(lst), imgsz=96, batch=256, device=a.device, verbose=False, stream=True)
        return np.stack([e.cpu().numpy().ravel() for e in out])

    # tâm lớp nguồn: tối đa 300 box nhãn thật mỗi lớp từ --src-set
    rng = random.Random(0)
    per_cls: dict[int, list] = {i: [] for i in range(len(NU_NAMES))}
    src_imgs = [ln for ln in a.src_set.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng.shuffle(src_imgs)
    for img in src_imgs:
        p = Path(img)
        lp = p.parent.parent.parent / "labels" / p.parent.name / f"{p.stem}.txt"
        if not lp.exists():
            continue
        for ln in lp.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if len(v) == 5 and len(per_cls[int(v[0])]) < 300:
                cx, cy, w, h = map(float, v[1:])
                if w * h > 0.0004:
                    per_cls[int(v[0])].append((img, [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
        if all(len(v) >= 300 for v in per_cls.values()):
            break
    centroids = {}
    for c, items in per_cls.items():
        if items:
            centroids[c] = embed(crops(sorted(items), f"s{c}_")).mean(axis=0).tolist()
    flat = [(str(targets[k]), b) for k, v in sorted(job.items()) for b in v]
    feats = embed(crops([(p, b[:4]) for p, b in flat], "t"))
    ot_cls = sinkhorn_classes(feats, [int(b[5]) for _, b in flat], centroids)
    kept: dict = {k: [] for k in job}
    it = iter(ot_cls)
    for k, v in sorted(job.items()):
        for b in v:
            if next(it) == int(b[5]):
                kept[k].append(b)
    (a.out / "preds" / f"{tag}.ot.json").write_text(json.dumps(kept), encoding="utf-8")
    shutil.rmtree(crop_dir, ignore_errors=True)


# ---------- điều phối ----------
def sub(a, step: str, tag: str) -> None:
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--step", step, "--tag", tag])
    if r.returncode != 0:
        status(a.out, f"{tag}: bước {step} LỖI (mã {r.returncode})")
        raise SystemExit(1)


def preds_of(a, tag: str) -> dict:
    f = a.out / "preds" / f"{tag}.json"
    if not f.exists():
        status(a.out, f"dự đoán {tag} trên ảnh đích")
        sub(a, "predict", tag)
    return json.loads(f.read_text(encoding="utf-8"))


def metrics_of(a, tag: str) -> dict:
    f = a.out / "metrics" / f"{tag}.json"
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        sub(a, "eval", tag)
        m = json.loads(f.read_text(encoding="utf-8"))
        status(a.out, f"{tag}: " + "  ".join(f"{k} mAP50 {v['mAP50']}" for k, v in m.items()))
    return json.loads(f.read_text(encoding="utf-8"))


def train_run(a, tag: str, train_list: list[str]) -> None:
    if (a.out / "runs" / tag / "TRAIN_MIN").exists():
        return
    cfg = a.out / "runs_cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / f"{tag}.txt").write_text("\n".join(train_list), encoding="utf-8")
    write_yaml(cfg / f"{tag}.yaml", (cfg / f"{tag}.txt").as_posix(), a.src_val)
    if (a.out / "runs" / tag).exists():
        shutil.rmtree(a.out / "runs" / tag)
    status(a.out, f"{tag}: train {len(train_list)} ảnh x {a.epochs} epoch")
    sub(a, "train", tag)
    status(a.out, f"{tag}: train xong sau {(a.out / 'runs' / tag / 'TRAIN_MIN').read_text()} phút")


def apply_filter(a, flt: str, rnd: int, teacher_tag: str, targets: dict[str, Path], ref_share: dict | None) -> dict:
    kept = filter_conf(preds_of(a, teacher_tag), a.conf)
    if flt in ("b", "c"):
        kept = filter_agree(kept, preds_of(a, "zeroshot"), 0.5, a.zs_conf)
    if flt == "c" and ref_share:
        kept = filter_class_cap(kept, ref_share)
    if flt == "d":
        tag = f"d-r{rnd}"
        f = a.out / "preds" / f"{tag}.ot.json"
        if not f.exists():
            (a.out / "preds" / f"{tag}.ot_job.json").write_text(json.dumps(kept), encoding="utf-8")
            status(a.out, f"{tag}: lọc bằng Optimal Transport ({sum(map(len, kept.values()))} box)")
            sub(a, "ot", tag)
        kept = json.loads(f.read_text(encoding="utf-8"))
    return kept


def adapt(a, targets: dict[str, Path], filters: list[str], rounds: int) -> list[dict]:
    """Chạy đối chứng + các bộ lọc; trả các dòng kết quả."""
    src_list = [ln for ln in a.src_set.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if a.smoke:
        src_list = src_list[:48]
    rows = [{"run": "teacher0", "filter": "-", "round": 0, **metrics_of(a, "teacher0")}]

    def save(row):
        rows.append(row)
        (a.out / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        write_md(a.out, rows)

    if "ctrl" in filters:
        train_run(a, "ctrl", src_list)
        save({"run": "ctrl", "filter": "ctrl", "round": 1, "train_images": len(src_list),
              "train_min": float((a.out / "runs" / "ctrl" / "TRAIN_MIN").read_text()), **metrics_of(a, "ctrl")})  # fmt: skip
    b_share = None
    for flt in [f for f in filters if f != "ctrl"]:
        teacher = "teacher0"
        for rnd in range(1, rounds + 1):
            tag = f"{flt}-r{rnd}"
            if flt == "c" and rnd == 1:
                tag = "b-r1"  # vòng 1 của c trùng b theo định nghĩa
            kept = apply_filter(a, "b" if tag == "b-r1" else flt, rnd, teacher, targets, b_share)
            if tag == "b-r1":
                b_share = class_share(kept)
            info_f = a.out / "runs_cfg" / f"{tag}.pseudo.json"
            if not (a.out / "runs" / tag / "TRAIN_MIN").exists():
                imgs, cnt = write_pseudo(a.out / "runs_cfg" / tag, targets, kept)
                info = {"pseudo_images": len(imgs), "pseudo_boxes": sum(cnt.values()),
                        "pseudo_classes": {NU_NAMES[c]: n for c, n in sorted(cnt.items())}}  # fmt: skip
                (a.out / "runs_cfg").mkdir(exist_ok=True)
                info_f.write_text(json.dumps(info), encoding="utf-8")
                status(a.out, f"{tag}: nhãn giả {info['pseudo_boxes']} box trên {len(imgs)} / {len(targets)} ảnh, "
                              f"lớp {info['pseudo_classes']}")  # fmt: skip
                train_run(a, tag, src_list + imgs)
            info = json.loads(info_f.read_text(encoding="utf-8"))
            if not (flt == "c" and rnd == 1):
                save({"run": tag, "filter": flt, "round": rnd, "teacher": teacher,
                      "train_images": len(src_list) + info["pseudo_images"], **info,
                      "train_min": float((a.out / "runs" / tag / "TRAIN_MIN").read_text()), **metrics_of(a, tag)})  # fmt: skip
            teacher = tag
    return rows


def write_md(out: Path, rows: list[dict]) -> None:
    def f(m, k, c=None):
        if k not in m:
            return "—"
        return f"{m[k]['per_class'].get(c, {}).get('ap50', 0):.3f}" if c else f"{m[k]['mAP50']:.3f}"

    md = ["# Tự huấn luyện với nhãn giả có lọc", "",
          "| Run | Bộ lọc | Vòng | KITTI val AP50 3 lớp | car | truck | pedestrian | nuImages val mAP50 | Ảnh nhãn giả | Box nhãn giả | Tỉ lệ lớp nhãn giả | Train (phút) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        n = r.get("pseudo_boxes") or 0
        share = ", ".join(f"{k} {v / n:.0%}" for k, v in (r.get("pseudo_classes") or {}).items() if v / max(n, 1) >= 0.005)
        md.append(f"| {r['run']} | {r['filter']} | {r['round']} | {f(r, 'kitti')} | {f(r, 'kitti', 'car')} | "
                  f"{f(r, 'kitti', 'truck')} | {f(r, 'kitti', 'pedestrian')} | {f(r, 'source')} | "
                  f"{r.get('pseudo_images', '—')} | {n or '—'} | {share or '—'} | {r.get('train_min', '—')} |")  # fmt: skip
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ---------- dashcam ----------
def extract_frames(video: Path, dst: Path, fps: float) -> int:
    import cv2

    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / fps))
    dst.mkdir(parents=True, exist_ok=True)
    i = n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(dst / f"{video.stem}__{i:06d}.jpg"))
            n += 1
        i += 1
    cap.release()
    return n


def frame_at(video: Path, sec: float):
    import cv2

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(sec * (cap.get(cv2.CAP_PROP_FPS) or 30.0)))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def step_view(a, tag: str) -> None:
    """Số box >= 0.30 theo lớp và ảnh vẽ box trên các frame cố định của video để riêng, cho mô hình `tag`."""
    import cv2

    model = load_model(a, tag)
    hold = next(v for v in sorted(a.videos.glob("*.mp4")) if a.holdout.lower() in v.stem.lower())
    view = a.out / "view"
    view.mkdir(exist_ok=True)
    res = {}
    for sec in a.view_times:
        img = frame_at(hold, sec)
        if img is None:
            continue
        r = model.predict(img, imgsz=a.imgsz, conf=0.10, device=a.device, verbose=False)[0]
        boxes = [(xy, s, int(c)) for xy, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        keep = [b for b in boxes if b[1] >= 0.30]
        res[f"{sec:g}"] = {"kept": dict(Counter(NU_NAMES[c] for _, _, c in keep)),
                           "boxes": [{"cls": NU_NAMES[c], "score": round(s, 3), "xyxy": [round(v) for v in xy]}
                                     for xy, s, c in boxes]}  # fmt: skip
        for xy, s, c in boxes:
            col = (60, 220, 60) if s >= 0.30 else (0, 160, 255)
            p1, p2 = (int(xy[0]), int(xy[1])), (int(xy[2]), int(xy[3]))
            cv2.rectangle(img, p1, p2, col, 2)
            cv2.putText(img, f"{NU_NAMES[c]} {s:.2f}", (p1[0], max(14, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.imencode(".jpg", img)[1].tofile(str(view / f"{sec:05.1f}s_{tag}.jpg"))
    (a.out / "view" / f"{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def run_dashcam(a) -> None:
    vids = sorted(a.videos.glob("*.mp4"))
    hold = [v for v in vids if a.holdout.lower() in v.stem.lower()]
    if len(hold) != 1:
        raise SystemExit(f"--holdout '{a.holdout}' phải khớp đúng một video, đang khớp {len(hold)}")
    frames = a.out / "frames"
    done = a.out / "frames.json"
    if not done.exists():
        info = {}
        for v in vids:
            if v in hold:
                continue
            info[v.name] = extract_frames(v, frames, a.fps)
            status(a.out, f"cắt {info[v.name]} frame từ {v.name}")
        done.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    targets = {p.stem: p for p in list_images(frames)}
    if a.smoke:
        targets = dict(list(targets.items())[:48])
    if not targets:
        raise SystemExit("Không có frame đích: cần ít nhất một video ngoài video để riêng")
    status(a.out, f"dashcam: {len(targets)} frame đích từ {len(vids) - 1} video; để riêng {hold[0].name}")
    adapt(a, targets, [a.filter], 1)
    for tag in ("teacher0", "zeroshot", f"{'b' if a.filter == 'c' else a.filter}-r1"):
        if not (a.out / "view" / f"{tag}.json").exists():
            sub(a, "view", tag)
    md = ["# Dashcam đêm: số box >= 0.30 trên frame cố định của video để riêng (định tính, không có nhãn)", "",
          "| Giây | Mô hình | " + " | ".join(NU_NAMES) + " | Tổng |", "|---|---|" + "---|" * (len(NU_NAMES) + 1)]  # fmt: skip
    for sec in a.view_times:
        for tag, name in (("teacher0", "full"), ("zeroshot", "gốc zero-shot"), (f"{'b' if a.filter == 'c' else a.filter}-r1", "sau thích nghi")):
            k = json.loads((a.out / "view" / f"{tag}.json").read_text(encoding="utf-8")).get(f"{sec:g}", {}).get("kept", {})
            md.append(f"| {sec:g} | {name} | " + " | ".join(str(k.get(n, 0)) for n in NU_NAMES) + f" | {sum(k.values())} |")
    (a.out / "view.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    status(a.out, "===== XONG =====")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exp", choices=["kitti", "dashcam"])
    ap.add_argument("--data", required=True, help="data.yaml nuImages (lấy tập val để chấm miền nguồn)")
    ap.add_argument("--src-set", required=True, type=Path, help="danh sách ảnh nuImages có nhãn (sets/weak-r3.txt của al_sim.py)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--teacher", required=True, type=Path, help="trọng số đã học miền nguồn (bản full)")
    ap.add_argument("--base", default="yoloe-26l-seg.pt", help="trọng số gốc cho bộ lọc b / c (zero-shot)")
    ap.add_argument("--kitti", type=Path, default=None, help="thư mục kết quả của kitti_exp.py (prepare.json)")
    ap.add_argument("--videos", type=Path, default=None)
    ap.add_argument("--holdout", default="phan 1", help="chuỗi con của tên video để riêng làm tập xem")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--view-times", nargs="+", type=float, default=[8.0, 8.5, 11.0, 20.0, 35.0])
    ap.add_argument("--filters", nargs="+", default=["ctrl", "a", "b", "c"], choices=["ctrl", "a", "b", "c", "d"])
    ap.add_argument("--filter", default="a", choices=["a", "b", "c", "d"], help="dashcam: bộ lọc dùng")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--zs-conf", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-source-eval", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="chạy thử: 48 ảnh nguồn + 48 ảnh đích, 1 epoch, 1 vòng")
    ap.add_argument("--step", choices=["predict", "train", "eval", "ot", "view"], default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tag", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    from ultralytics.utils import YAML

    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    a.teacher = a.teacher.resolve()
    d = YAML.load(a.data)
    a.src_val = (Path(d.get("path") or Path(a.data).parent) / d["val"]).as_posix()
    a.src_val_yaml = write_yaml(a.out / "src_val.yaml", a.src_val, a.src_val)
    if a.smoke:
        a.epochs, a.rounds = 1, 1
    if a.exp == "kitti":
        if not a.kitti:
            ap.error("kitti cần --kitti")
        prep = json.loads((a.kitti / "prepare.json").read_text(encoding="utf-8"))
        targets = {p.stem: p for p in list_images(Path(prep["train"]))}
        if a.smoke:
            targets = dict(list(targets.items())[:48])
    else:
        if not a.videos:
            ap.error("dashcam cần --videos")
        targets = {p.stem: p for p in list_images(a.out / "frames")} if (a.out / "frames").exists() else {}
        if a.smoke:
            targets = dict(list(targets.items())[:48])
    if a.step == "predict":
        return step_predict(a, a.tag, targets)
    if a.step == "train":
        return step_train(a, a.tag)
    if a.step == "eval":
        return step_eval(a, a.tag)
    if a.step == "ot":
        return step_ot(a, a.tag, targets)
    if a.step == "view":
        return step_view(a, a.tag)
    if a.exp == "kitti":
        status(a.out, f"KITTI: {len(targets)} ảnh đích (train, không dùng nhãn); nguồn {a.src_set.name}")
        adapt(a, targets, a.filters, a.rounds)
        status(a.out, "===== XONG =====")
    else:
        run_dashcam(a)


if __name__ == "__main__":
    main()
