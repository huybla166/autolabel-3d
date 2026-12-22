"""Mô hình 2D mặc định tổng quát hơn: chấm nhiều mô hình trên nhiều miền (kể cả miền chưa từng train) và train bản
đa miền bằng nhãn giả, để thay mô hình mặc định một lần thay vì thích nghi theo từng dự án.

    python tools2d/generalize.py --data D:/Data/nuimages_yolo/data.yaml --src-set <al_sim>/sets/weak-r3.txt \
        --teacher weights/yoloe-26l-nuimages-full-1280.pt --kitti <results>/kitti \
        --dashcam-frames <results>/self_train_dashcam/frames --videos "<dashcam_vn>/video da cat" --holdout "phan 1" \
        --bdd D:/Data/bdd100k --model ctrl=<...>/ctrl/weights/last.pt --out <results>/generalize

Tập chấm (nhãn quy về chỉ số lớp nuImages):
    kitti   KITTI val 1.496 ảnh, 3 lớp chung car / truck / pedestrian (prepare.json của kitti_exp.py)
    nuimg   2.000 ảnh ngẫu nhiên (seed 0) của nuImages val, 10 lớp: kiểm tra không quên miền nguồn
    bdd     BDD100K val (nếu có --bdd): car, truck, bus, pedestrian, bicycle, motorcycle; tách theo ngày / đêm / mưa.
            BDD vẽ người lái (rider) riêng với xe; nuImages gộp người lái vào box xe, nên box rider được gộp vào box xe
            máy / xe đạp chồng lên nó nhiều nhất. BDD không dùng để train ở bất kỳ bước nào: là miền chưa thấy.
    view    5 frame cố định của video dashcam để riêng (không nhãn): đếm box và vẽ ảnh

Mô hình chấm: full (--teacher), zeroshot (YOLOE gốc, prompt 10 lớp), các --model tên=đường_dẫn, g1, g2, và gộp
full + zeroshot (fuse_fill: giữ mọi box của full, thêm box zero-shot không trùng box cùng lớp của full, điểm x w).

Train (từ trọng số full, 8 epoch, giống self_train.py, bộ lọc a = nhãn giả điểm >= 0.5 của full):
    g1  8.000 frame nuImages + nhãn giả trên KITTI train (không dùng nhãn) + frame dashcam (trừ video để riêng)
    g2  như g1 + tăng cường mạnh hơn: scale 0.9 (vật sát ống kính, bị cắt mép), hsv_v 0.6 (tối / chói), translate 0.2

AP50 tự tính (nội suy 101 điểm như Ultralytics, ghép tham lam theo điểm, IoU >= 0.5) trên dự đoán điểm >= 0.01, nên
so sánh giữa các mô hình trong bảng này là công bằng; số tuyệt đối có thể lệch vài phần nghìn so với model.val().
Mỗi bước nặng chạy trong tiến trình riêng, xong thì bỏ qua (chạy lại để thêm BDD khi đã tải về).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from self_train import (  # noqa: E402
    NU_NAMES,
    filter_conf,
    finetune_trainer,
    frame_at,
    iou,
    list_images,
    write_pseudo,
    write_yaml,
)

KITTI_CLS = [0, 1, 5]
BDD_CLS = [0, 1, 2, 5, 6, 7]
BDD4_CLS = [0, 1, 2, 5]
BDD_MAP = {"car": 0, "truck": 1, "bus": 2, "pedestrian": 5, "bicycle": 6, "motorcycle": 7,
           "person": 5, "bike": 6, "motor": 7}  # 3 tên cuối: định dạng nhãn cũ (2018, bản trên Kaggle)
STRONG_AUG = {"scale": 0.9, "hsv_v": 0.6, "translate": 0.2}
FUSE_W = (0.3, 0.5, 1.0)


def status(out: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(out / "generalize.status", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------- chấm điểm (thuần Python / numpy, có test) ----------
def ap101(recall, precision) -> float:
    """AP nội suy 101 điểm, cùng cách với ultralytics.utils.metrics.compute_ap."""
    import numpy as np

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapezoid") else float(np.trapz(np.interp(x, mrec, mpre), x))


def evaluate(preds: dict, labels: dict, classes: list[int], stems: list[str] | None = None, thr: float = 0.5) -> dict:
    """AP50 từng lớp. preds {stem: [[x1,y1,x2,y2,score,cls]]}, labels {stem: [[x1,y1,x2,y2,cls]]}, toạ độ chuẩn hoá
    (IoU không đổi khi co giãn riêng từng trục nên không cần kích thước ảnh). Lớp ngoài `classes` bị bỏ qua."""
    import numpy as np

    stems = list(labels) if stems is None else stems
    per = {}
    for c in classes:
        scores, tps, n_gt = [], [], 0
        for s in stems:
            gt = [g for g in labels.get(s, []) if int(g[4]) == c]
            n_gt += len(gt)
            used = [False] * len(gt)
            for p in sorted((p for p in preds.get(s, []) if int(p[5]) == c), key=lambda p: -p[4]):
                best, bi = thr, -1
                for i, g in enumerate(gt):
                    if not used[i]:
                        v = iou(p, g)
                        if v >= best:
                            best, bi = v, i
                if bi >= 0:
                    used[bi] = True
                scores.append(p[4])
                tps.append(1.0 if bi >= 0 else 0.0)
        if n_gt == 0:
            continue
        order = np.argsort(-np.asarray(scores)) if scores else np.zeros(0, int)
        tp = np.asarray(tps)[order] if scores else np.zeros(0)
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        rec = ctp / n_gt
        prec = ctp / np.maximum(ctp + cfp, 1e-16)
        per[NU_NAMES[c]] = {"ap50": round(ap101(rec, prec), 4) if scores else 0.0, "gt": n_gt}
    k = max(len(per), 1)
    return {"mAP50": round(sum(v["ap50"] for v in per.values()) / k, 4), "images": len(stems), "per_class": per}


def fuse_fill(primary: dict, secondary: dict, w: float = 0.5, thr: float = 0.5) -> dict:
    """Giữ mọi box của primary; thêm box của secondary không trùng (IoU >= thr) box cùng lớp nào của primary, điểm x w."""
    out = {}
    for k in set(primary) | set(secondary):
        p = list(primary.get(k, []))
        add = [[*s[:4], round(s[4] * w, 4), s[5]] for s in secondary.get(k, [])
               if not any(int(q[5]) == int(s[5]) and iou(q, s) >= thr for q in p)]  # fmt: skip
        out[k] = p + add
    return out


def bdd_convert(frames: list[dict], width: float = 1280.0, height: float = 720.0) -> tuple[dict, dict]:
    """Nhãn det_20 của BDD100K -> ({stem: [[x1,y1,x2,y2,cls]]}, {stem: thuộc tính}). Rider gộp vào box xe máy / xe đạp
    chồng lên nhiều nhất (quy ước nuImages); rider không chồng xe nào thì bỏ. Lớp khác (đèn, biển, tàu...) bỏ."""
    labels, attrs = {}, {}
    for fr in frames:
        stem = Path(fr["name"]).stem
        attrs[stem] = {k: fr.get("attributes", {}).get(k, "undefined") for k in ("timeofday", "weather", "scene")}
        boxes, riders = [], []
        for lb in fr.get("labels") or []:
            b = lb.get("box2d")
            if not b:
                continue
            xyxy = [b["x1"] / width, b["y1"] / height, b["x2"] / width, b["y2"] / height]
            if lb["category"] == "rider":
                riders.append(xyxy)
            elif lb["category"] in BDD_MAP:
                boxes.append([*xyxy, BDD_MAP[lb["category"]]])
        for r in riders:
            cyc = [b for b in boxes if b[4] in (6, 7)]
            if not cyc:
                continue
            b = max(cyc, key=lambda b: iou(r, b))
            if iou(r, b) > 0:
                b[0], b[1], b[2], b[3] = min(b[0], r[0]), min(b[1], r[1]), max(b[2], r[2]), max(b[3], r[3])
        labels[stem] = [[round(v, 5) for v in b[:4]] + [b[4]] for b in boxes]
    return labels, attrs


def yolo_labels(img: Path) -> list[list[float]]:
    lp = img.parent.parent.parent / "labels" / img.parent.name / f"{img.stem}.txt"
    out = []
    if lp.exists():
        for ln in lp.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if len(v) == 5:
                c, cx, cy, w, h = int(v[0]), *map(float, v[1:])
                out.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, c])
    return out


# ---------- tập dữ liệu ----------
def build_sets(a) -> dict[str, dict]:
    """Ghi <out>/sets/<tên>.json: {"images": {stem: đường dẫn}, "labels": {...}, "classes": [...], "attrs": {...}}."""
    sd = a.out / "sets"
    sd.mkdir(exist_ok=True)
    n_max = 24 if a.smoke else None

    def save(name, data):
        (sd / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
        status(a.out, f"tập {name}: {len(data['images'])} ảnh" + (f", {sum(map(len, data['labels'].values()))} box" if data.get("labels") else ""))

    if not (sd / "kitti.json").exists():
        prep = json.loads((a.kitti / "prepare.json").read_text(encoding="utf-8"))
        imgs = list_images(Path(prep["common_yaml"]).parent / "common" / "images" / "val")[:n_max]
        save("kitti", {"images": {p.stem: str(p) for p in imgs}, "labels": {p.stem: yolo_labels(p) for p in imgs},
                       "classes": KITTI_CLS})  # fmt: skip
    if not (sd / "nuimg.json").exists():
        sv = Path(a.src_val)
        imgs = list_images(sv) if sv.is_dir() else [Path(x) for x in sv.read_text(encoding="utf-8").split() if x]
        imgs = sorted(random.Random(0).sample(imgs, min(2000, len(imgs))))[:n_max]
        save("nuimg", {"images": {p.stem: str(p) for p in imgs}, "labels": {p.stem: yolo_labels(p) for p in imgs},
                       "classes": list(range(len(NU_NAMES)))})  # fmt: skip
    if not (sd / "tgt.json").exists():
        prep = json.loads((a.kitti / "prepare.json").read_text(encoding="utf-8"))
        imgs = list_images(Path(prep["train"])) + list_images(a.dashcam_frames)
        if n_max:
            imgs = imgs[:n_max] + list_images(a.dashcam_frames)[:n_max]
        save("tgt", {"images": {p.stem: str(p) for p in imgs}})
    if not (sd / "view.json").exists():
        hold = [v for v in sorted(a.videos.glob("*.mp4")) if a.holdout.lower() in v.stem.lower()]
        if len(hold) != 1:
            raise SystemExit(f"--holdout '{a.holdout}' phải khớp đúng một video, đang khớp {len(hold)}")
        import cv2

        vd = a.out / "view_frames"
        vd.mkdir(exist_ok=True)
        imgs = {}
        for sec in a.view_times:
            img = frame_at(hold[0], sec)
            if img is not None:
                p = vd / f"{sec:05.1f}s.jpg"
                cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(p))
                imgs[p.stem] = str(p)
        save("view", {"images": imgs})
    if a.bdd and not (sd / "bdd.json").exists():
        js = next(iter(sorted(a.bdd.rglob("det_val.json")) + sorted(a.bdd.rglob("*labels_images_val.json"))), None)
        imd = next((d for d in sorted(a.bdd.rglob("val")) if d.is_dir() and d.parent.name == "100k"), None)
        if js is None or imd is None:
            status(a.out, f"BDD: chưa thấy det_val.json và images/100k/val trong {a.bdd}, bỏ qua tập bdd")
        else:
            labels, attrs = bdd_convert(json.loads(js.read_text(encoding="utf-8")))
            imgs = {p.stem: str(p) for p in list_images(imd) if p.stem in labels}
            stems = sorted(imgs)
            if a.bdd_max and len(stems) > a.bdd_max:
                stems = sorted(random.Random(0).sample(stems, a.bdd_max))
            stems = stems[:n_max]
            save("bdd", {"images": {s: imgs[s] for s in stems}, "labels": {s: labels[s] for s in stems},
                         "attrs": {s: attrs[s] for s in stems}, "classes": BDD_CLS})  # fmt: skip
    return {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(sd.glob("*.json"))}


# ---------- các bước nặng (tiến trình riêng) ----------
def weights_of(a, tag: str) -> str | None:
    if tag == "full":
        return str(a.teacher)
    if tag in ("g1", "g2"):
        return str(a.out / "runs" / tag / "weights" / "last.pt")
    return a.models.get(tag)


def step_predict(a, tag: str, set_name: str) -> None:
    from finetune_yoloe import build
    from ultralytics import YOLOE

    images = json.loads((a.out / "sets" / f"{set_name}.json").read_text(encoding="utf-8"))["images"]
    if tag == "zeroshot":
        model = build(a.base)
        model.set_classes(NU_NAMES, model.get_text_pe(NU_NAMES))
    else:
        model = YOLOE(weights_of(a, tag))
    src = a.out / "preds" / f"{tag}__{set_name}.txt"
    src.write_text("\n".join(images.values()), encoding="utf-8")  # nguồn .txt: list đường dẫn làm Ultralytics nạp hết vào RAM
    out = {}
    for r in model.predict(str(src), imgsz=a.imgsz, conf=0.01, batch=16, device=a.device, half=str(a.device) != "cpu",
                           verbose=False, stream=True):  # fmt: skip
        b = r.boxes
        out[Path(r.path).stem] = [[*[round(v, 5) for v in xy], round(s, 4), int(c)]
                                  for xy, s, c in zip(b.xyxyn.tolist(), b.conf.tolist(), b.cls.tolist())]  # fmt: skip
    if set(out) != set(images):
        raise SystemExit(f"{tag} / {set_name}: dự đoán được {len(out)} / {len(images)} ảnh")
    (a.out / "preds" / f"{tag}__{set_name}.json").write_text(json.dumps(out), encoding="utf-8")
    src.unlink()


def step_train(a, tag: str) -> None:
    from ultralytics import YOLOE

    t0 = time.time()
    aug = STRONG_AUG if tag == "g2" else {}
    YOLOE(str(a.teacher)).train(
        data=str(a.out / "runs_cfg" / f"{tag}.yaml"), imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device,
        optimizer="AdamW", warmup_bias_lr=0.0, momentum=0.9, weight_decay=0.025, lr0=2e-4, lrf=0.1, cos_lr=True,
        epochs=a.epochs, close_mosaic=min(2, a.epochs), val=False, seed=0, trainer=finetune_trainer(),
        project=str(a.out / "runs"), name=tag, exist_ok=True, plots=False, **aug)  # fmt: skip
    (a.out / "runs" / tag / "TRAIN_MIN").write_text(f"{(time.time() - t0) / 60:.1f}", encoding="utf-8")


# ---------- điều phối ----------
def sub(a, step: str, tag: str, set_name: str = "") -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--step", step, "--tag", tag]
    if set_name:
        cmd += ["--set", set_name]
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        status(a.out, f"{tag}: bước {step} {set_name} LỖI (mã {r.returncode})")
        raise SystemExit(1)


def preds(a, tag: str, set_name: str) -> dict:
    f = a.out / "preds" / f"{tag}__{set_name}.json"
    if not f.exists():
        t0 = time.time()
        sub(a, "predict", tag, set_name)
        status(a.out, f"dự đoán {tag} trên {set_name}: {time.time() - t0:.0f} s")
    return json.loads(f.read_text(encoding="utf-8"))


def train_g(a, tag: str, src_list: list[str], tgt_images: dict) -> dict:
    info_f = a.out / "runs_cfg" / f"{tag}.pseudo.json"
    if (a.out / "runs" / tag / "TRAIN_MIN").exists():
        return json.loads(info_f.read_text(encoding="utf-8"))
    kept = filter_conf(preds(a, "full", "tgt"), a.conf)
    run = a.out / "runs_cfg" / tag
    imgs, cnt = write_pseudo(run, {k: Path(v) for k, v in tgt_images.items()}, kept)
    dom = Counter("dashcam" if "__" in Path(p).stem else "kitti" for p in imgs)
    info = {"pseudo_images": len(imgs), "pseudo_boxes": sum(cnt.values()), "pseudo_domains": dict(dom),
            "pseudo_classes": {NU_NAMES[c]: n for c, n in sorted(cnt.items())},
            "aug": STRONG_AUG if tag == "g2" else "mặc định"}  # fmt: skip
    cfg = a.out / "runs_cfg"
    (cfg / f"{tag}.txt").write_text("\n".join(src_list + imgs), encoding="utf-8")
    write_yaml(cfg / f"{tag}.yaml", (cfg / f"{tag}.txt").as_posix(), a.src_val)
    if (a.out / "runs" / tag).exists():
        shutil.rmtree(a.out / "runs" / tag)
    status(a.out, f"{tag}: train {len(src_list) + len(imgs)} ảnh ({info['pseudo_boxes']} box nhãn giả, {dict(dom)}) "
                  f"x {a.epochs} epoch, tăng cường {info['aug']}")  # fmt: skip
    sub(a, "train", tag)
    info["train_min"] = float((a.out / "runs" / tag / "TRAIN_MIN").read_text())
    info_f.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    status(a.out, f"{tag}: train xong sau {info['train_min']} phút")
    return info


def score_all(a, sets: dict, tags: list[str]) -> list[dict]:
    """Bảng điểm: mỗi mô hình / bản gộp một dòng, mỗi tập (và tập con BDD) một cột."""
    rows = []
    cache: dict = {}

    def get(tag, s):
        if (tag, s) not in cache:
            cache[(tag, s)] = preds(a, tag, s)
        return cache[(tag, s)]

    eval_sets = [s for s in ("kitti", "nuimg", "bdd") if s in sets]
    variants = [(t, None) for t in tags] + [("full+zs", w) for w in FUSE_W]
    for tag, w in variants:
        row = {"model": tag if w is None else f"full+zeroshot w={w}"}
        for s in eval_sets:
            d = sets[s]
            p = get(tag, s) if w is None else fuse_fill(get("full", s), get("zeroshot", s), w)
            row[s] = evaluate(p, d["labels"], d["classes"])
            if s == "bdd":
                at = d["attrs"]
                row["bdd4"] = evaluate(p, d["labels"], BDD4_CLS)
                for name, f in (("bdd_day", lambda x: x["timeofday"] == "daytime"),
                                ("bdd_night", lambda x: x["timeofday"] == "night"),
                                ("bdd_rain", lambda x: x["weather"] == "rainy")):  # fmt: skip
                    st = [k for k in d["labels"] if f(at[k])]
                    if st:
                        row[name] = evaluate(p, d["labels"], d["classes"], st)
        rows.append(row)
        status(a.out, f"điểm {row['model']}: " + "  ".join(f"{k} {v['mAP50']:.3f}" for k, v in row.items() if k != "model"))
    return rows


def draw_views(a, sets: dict, tags: list[str]) -> list[str]:
    import cv2
    import numpy as np

    vd = a.out / "view"
    vd.mkdir(exist_ok=True)
    md = ["| Frame | Mô hình | " + " | ".join(NU_NAMES) + " | Tổng |", "|---|---|" + "---|" * (len(NU_NAMES) + 1)]
    best_w = 0.5
    variants = [(t, preds(a, t, "view")) for t in tags]
    variants.append((f"full+zeroshot w={best_w}", fuse_fill(preds(a, "full", "view"), preds(a, "zeroshot", "view"), best_w)))
    for stem, path in sorted(sets["view"]["images"].items()):
        for tag, p in variants:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            boxes = [b for b in p.get(stem, []) if b[4] >= 0.10]
            keep = Counter(NU_NAMES[int(b[5])] for b in boxes if b[4] >= 0.30)
            for b in boxes:
                col = (60, 220, 60) if b[4] >= 0.30 else (0, 160, 255)
                p1, p2 = (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h))
                cv2.rectangle(img, p1, p2, col, 2)
                cv2.putText(img, f"{NU_NAMES[int(b[5])]} {b[4]:.2f}", (p1[0], max(14, p1[1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)  # fmt: skip
            safe = tag.replace("+", "_").replace(" ", "_").replace("=", "")
            cv2.imencode(".jpg", img)[1].tofile(str(vd / f"{stem}_{safe}.jpg"))
            md.append(f"| {stem} | {tag} | " + " | ".join(str(keep.get(n, 0)) for n in NU_NAMES) + f" | {sum(keep.values())} |")
    return md


def write_report(a, rows: list[dict], train_info: dict, view_md: list[str]) -> None:
    cols = [c for c in ("kitti", "nuimg", "bdd", "bdd4", "bdd_day", "bdd_night", "bdd_rain") if any(c in r for r in rows)]
    head = {"kitti": "KITTI val 3 lớp", "nuimg": "nuImages val 2k", "bdd": "BDD val 6 lớp", "bdd4": "BDD 4 lớp xe+người",
            "bdd_day": "BDD ngày", "bdd_night": "BDD đêm", "bdd_rain": "BDD mưa"}  # fmt: skip
    md = ["# Mô hình 2D tổng quát: chấm nhiều miền", "", "AP50 (mAP trên các lớp của từng tập). BDD100K chưa từng dùng để train.", "",
          "| Mô hình | " + " | ".join(head[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]  # fmt: skip
    for r in rows:
        md.append(f"| {r['model']} | " + " | ".join(f"{r[c]['mAP50']:.3f}" if c in r else "—" for c in cols) + " |")
    md += ["", "## AP50 từng lớp", ""]
    for c in cols:
        names = sorted({n for r in rows if c in r for n in r[c]["per_class"]}, key=NU_NAMES.index)
        md += [f"### {head[c]}", "", "| Mô hình | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for r in rows:
            if c in r:
                md.append(f"| {r['model']} | " + " | ".join(f"{r[c]['per_class'].get(n, {}).get('ap50', 0):.3f}" for n in names) + " |")
        md.append("")
    md += ["## Train", "", "```", json.dumps(train_info, indent=1, ensure_ascii=False), "```", "",
           "## Dashcam để riêng: số box >= 0.30 (định tính)", "", *view_md, ""]  # fmt: skip
    (a.out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (a.out / "summary.json").write_text(json.dumps({"scores": rows, "train": train_info}, indent=1, ensure_ascii=False), encoding="utf-8")


def run(a) -> None:
    sets = build_sets(a)
    src_list = [ln for ln in a.src_set.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if a.smoke:
        src_list = src_list[:48]
    base = ["full", "zeroshot", *a.models]
    train_info = {}
    rows = score_all(a, sets, base)  # có số của các mô hình sẵn có trước khi train (vài giờ)
    write_report(a, rows, train_info, [])
    if not a.skip_train:
        for tag in ("g1", "g2"):
            train_info[tag] = train_g(a, tag, src_list, sets["tgt"]["images"])
        base += ["g1", "g2"]
        rows = score_all(a, sets, base)
    view_md = draw_views(a, sets, base)
    write_report(a, rows, train_info, view_md)
    status(a.out, "===== XONG =====" + ("" if "bdd" in sets else " (chưa có BDD: tải về rồi chạy lại để thêm cột BDD)"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="data.yaml nuImages")
    ap.add_argument("--src-set", required=True, type=Path, help="danh sách ảnh nuImages có nhãn (sets/weak-r3.txt của al_sim.py)")
    ap.add_argument("--teacher", required=True, type=Path, help="trọng số full (mô hình mặc định hiện tại)")
    ap.add_argument("--base", default="yoloe-26l-seg.pt", help="YOLOE gốc cho zero-shot")
    ap.add_argument("--kitti", required=True, type=Path, help="thư mục kết quả kitti_exp.py (prepare.json)")
    ap.add_argument("--dashcam-frames", required=True, type=Path, help="frame dashcam đã cắt (không gồm video để riêng)")
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--holdout", default="phan 1")
    ap.add_argument("--view-times", nargs="+", type=float, default=[8.0, 8.5, 11.0, 20.0, 35.0])
    ap.add_argument("--bdd", type=Path, default=None, help="thư mục giải nén BDD100K (cần images/100k/val và det_val.json)")
    ap.add_argument("--bdd-max", type=int, default=0, help="giới hạn số ảnh BDD val (0 = cả 10.000)")
    ap.add_argument("--model", action="append", default=[], help="thêm mô hình để chấm: tên=đường_dẫn.pt")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-train", action="store_true", help="chỉ chấm các mô hình sẵn có")
    ap.add_argument("--smoke", action="store_true", help="chạy thử: 24 ảnh mỗi tập, 48 ảnh nguồn, 1 epoch")
    ap.add_argument("--step", choices=["predict", "train"], default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tag", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--set", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    from ultralytics.utils import YAML

    a.out = a.out.resolve()
    (a.out / "preds").mkdir(parents=True, exist_ok=True)
    a.teacher = a.teacher.resolve()
    a.models = {}
    for m in a.model:
        name, _, path = m.partition("=")
        if not path or name in ("full", "zeroshot", "g1", "g2") or not Path(path).exists():
            ap.error(f"--model {m}: cần tên=đường_dẫn tới file có thật, tên khác full / zeroshot / g1 / g2")
        a.models[name] = str(Path(path).resolve())
    d = YAML.load(a.data)
    a.src_val = (Path(d.get("path") or Path(a.data).parent) / d["val"]).as_posix()
    if a.smoke:
        a.epochs = 1
    if a.step == "predict":
        return step_predict(a, a.tag, a.set)
    if a.step == "train":
        return step_train(a, a.tag)
    run(a)


if __name__ == "__main__":
    main()
