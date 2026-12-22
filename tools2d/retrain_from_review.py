"""Vòng học từ nhãn người đã duyệt (nửa sau của active learning trong sản phẩm): gom frame đã approve của các dự án
thành dataset YOLO, train tiếp detector mặc định vài epoch, chấm trước / sau trên phần giữ lại và trên nuImages val
(để biết có quên miền gốc không), rồi đóng gói trọng số mới.

    python tools2d/retrain_from_review.py --project data/projects/<id> [--project ...] \
        --weights weights/yoloe-26l-multidomain-1280.pt --replay E:/Data/nuimages_yolo/data.yaml --replay-n 2000 \
        --epochs 5 --out results/retrain

Chỉ dùng:
  - frame `approved`, object `review.status == approved`, box / lớp cuối của người (`final_bbox`, `final_label`);
  - lớp trong tập 10 lớp của trọng số (lớp người dùng thêm bị bỏ qua và được đếm: detector tập lớp đóng không học
    thêm lớp mới được bằng cách này).
Chia giữ lại theo scene / video (--holdout 0.2): không cho frame cùng chuỗi vào cả train lẫn giữ lại.
Replay: trộn thêm N frame nuImages (nhãn thật) để không quên miền gốc; không có thì bỏ qua và ghi rõ trong báo cáo.
Kết quả: <out>/<tag>/report.md, metrics.json, weights/yoloe-26l-review-<tag>.pt (+ .sha256). Đổi mặc định bằng cách
đặt `detection.yoloe.weights` tới file đó (configs/autolabel.yaml hoặc ⚙ Cài đặt).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from self_train import (  # noqa: E402
    NU_NAMES,
    box_metrics,
    finetune_trainer,
    list_images,
    write_yaml,
)

NAME_TO_ID = {n: i for i, n in enumerate(NU_NAMES)}
NAME_TO_ID.update({n.replace(" ", "_"): i for i, n in enumerate(NU_NAMES)})


def collect(project_dirs: list[Path]) -> tuple[list[dict], Counter]:
    """Frame đã approve của các dự án -> [{image: Path, scene, boxes: [[cls, x1, y1, x2, y2]], w, h}], đếm lớp bị bỏ."""
    from src.services.store import WorkspaceStore

    rows, skipped = [], Counter()
    for pd in project_dirs:
        ws = pd / "workspace"
        store = WorkspaceStore(ws)
        dataroot = None
        pj = pd / "project.json"
        if pj.is_file():
            stats = json.loads(pj.read_text(encoding="utf-8")).get("stats", {})
            dataroot = Path(stats["dataroot"]) if stats.get("dataroot") else pd / "dataset"
        for f in store.list_frames():
            if f.status != "approved":
                continue
            p = store.resolve(f.image.path) if f.image.path.startswith("@workspace") else (dataroot or pd / "dataset") / f.image.path
            if not p.is_file():
                skipped["thiếu ảnh"] += 1
                continue
            boxes = []
            for o in f.objects:
                if o.review.status != "approved":
                    continue
                label = o.review.final_label or o.label
                if label not in NAME_TO_ID:
                    skipped[f"lớp ngoài tập: {label}"] += 1
                    continue
                x1, y1, x2, y2 = o.review.final_bbox or o.bbox
                if x2 - x1 < 2 or y2 - y1 < 2:
                    skipped["box quá nhỏ"] += 1
                    continue
                boxes.append([NAME_TO_ID[label], x1, y1, x2, y2])
            rows.append({"image": p, "scene": f"{pd.name}/{f.scene}", "boxes": boxes, "w": f.image.width, "h": f.image.height})
    return rows, skipped


def split_by_scene(rows: list[dict], holdout: float, seed: int = 0) -> tuple[list[dict], list[dict]]:
    scenes = sorted({r["scene"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(scenes)
    n_hold = max(1, round(len(scenes) * holdout)) if len(scenes) > 1 and holdout > 0 else 0
    hold = set(scenes[:n_hold])
    return [r for r in rows if r["scene"] not in hold], [r for r in rows if r["scene"] in hold]


def write_split(run: Path, name: str, rows: list[dict]) -> Path:
    """Dataset YOLO: images/<name>/ (hardlink, không được thì copy) + labels/<name>/."""
    img_dir, lab_dir = run / "images" / name, run / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows):
        stem = f"{i:06d}_{r['image'].stem}"[:120]
        dst = img_dir / f"{stem}{r['image'].suffix.lower()}"
        if not dst.exists():
            try:
                import os

                os.link(r["image"], dst)
            except OSError:
                shutil.copy2(r["image"], dst)
        w, h = r["w"], r["h"]
        lines = [f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                 for c, x1, y1, x2, y2 in r["boxes"]]  # fmt: skip
        (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return img_dir


def add_replay(run: Path, data_yaml: Path, n: int, seed: int = 0) -> int:
    """Trộn N ảnh nuImages train (nhãn thật) vào images/train, labels/train."""
    import yaml

    d = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(d.get("path") or data_yaml.parent)
    if not base.is_dir():  # data.yaml ghi ổ đĩa cũ: lấy thư mục chứa data.yaml
        base = data_yaml.parent
    train_dir = base / d["train"]
    imgs = list_images(train_dir)
    random.Random(seed).shuffle(imgs)
    img_dir, lab_dir = run / "images" / "train", run / "labels" / "train"
    k = 0
    for p in imgs[:n]:
        lab = p.parent.parent.parent / "labels" / p.parent.name / f"{p.stem}.txt"
        if not lab.is_file():
            continue
        dst = img_dir / f"replay_{p.name}"
        if not dst.exists():
            try:
                import os

                os.link(p, dst)
            except OSError:
                shutil.copy2(p, dst)
        shutil.copy2(lab, lab_dir / f"replay_{p.stem}.txt")
        k += 1
    return k


def evaluate(weights: Path, data_yaml: Path, imgsz: int, device: str, batch: int) -> dict:
    from ultralytics import YOLOE

    m = YOLOE(str(weights))
    r = m.val(data=str(data_yaml), imgsz=imgsz, device=device, batch=batch, verbose=False, plots=False)
    return box_metrics(r)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--project", action="append", type=Path, required=True, help="thư mục dự án data/projects/<id> (lặp lại được)")
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "yoloe-26l-multidomain-1280.pt")
    ap.add_argument("--replay", type=Path, default=None, help="data.yaml nuImages YOLO để trộn ảnh gốc chống quên")
    ap.add_argument("--replay-n", type=int, default=2000)
    ap.add_argument("--holdout", type=float, default=0.2, help="tỉ lệ scene / video giữ lại để chấm")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M"))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "retrain")
    ap.add_argument("--min-frames", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true", help="chỉ gom dữ liệu và in thống kê")
    a = ap.parse_args()
    run = a.out / a.tag
    run.mkdir(parents=True, exist_ok=True)

    rows, skipped = collect(a.project)
    n_boxes = sum(len(r["boxes"]) for r in rows)
    per_cls = Counter(NU_NAMES[b[0]] for r in rows for b in r["boxes"])
    print(f"{len(rows)} frame đã duyệt, {n_boxes} box; bỏ qua: {dict(skipped)}", flush=True)
    print("theo lớp:", dict(per_cls), flush=True)
    if len(rows) < a.min_frames:
        raise SystemExit(f"Chỉ có {len(rows)} frame đã duyệt (< {a.min_frames}): chưa đủ để train lại")
    train_rows, hold_rows = split_by_scene(rows, a.holdout)
    write_split(run, "train", train_rows)
    hold_dir = write_split(run, "holdout", hold_rows) if hold_rows else None
    n_replay = add_replay(run, a.replay, a.replay_n) if a.replay and a.replay.is_file() else 0
    train_yaml = write_yaml(run / "train.yaml", str((run / "images" / "train").resolve()), str((hold_dir or run / "images" / "train").resolve()))
    hold_yaml = write_yaml(run / "holdout.yaml", str((run / "images" / "train").resolve()), str(hold_dir.resolve())) if hold_dir else None
    info = {"tag": a.tag, "projects": [str(p) for p in a.project], "frames": len(rows), "boxes": n_boxes, "per_class": dict(per_cls),
            "skipped": dict(skipped), "train_frames": len(train_rows), "holdout_frames": len(hold_rows), "replay_frames": n_replay,
            "epochs": a.epochs, "lr": a.lr, "base_weights": str(a.weights)}  # fmt: skip
    (run / "metrics.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.dry_run:
        print("dry-run xong:", run, flush=True)
        return

    from ultralytics import YOLOE

    before = {}
    if hold_yaml:
        before["holdout"] = evaluate(a.weights, hold_yaml, a.imgsz, a.device, a.batch)
    if a.replay and a.replay.is_file():
        before["nuimages_val"] = evaluate(a.weights, a.replay, a.imgsz, a.device, a.batch)
    print("trước:", {k: v["mAP50"] for k, v in before.items()}, flush=True)

    t0 = time.time()
    model = YOLOE(str(a.weights))
    model.train(data=str(train_yaml), imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device, optimizer="AdamW",
                warmup_bias_lr=0.0, momentum=0.9, weight_decay=0.025, lr0=a.lr, lrf=0.1, cos_lr=True, epochs=a.epochs,
                close_mosaic=min(2, a.epochs), val=False, seed=0, trainer=finetune_trainer(), project=str(run / "runs"),
                name="train", exist_ok=True, plots=False)  # fmt: skip
    train_min = (time.time() - t0) / 60
    last = run / "runs" / "train" / "weights" / "last.pt"
    out_w = ROOT / "weights" / f"yoloe-26l-review-{a.tag}.pt"
    shutil.copy2(last, out_w)
    (out_w.with_suffix(".pt.sha256")).write_text(f"{sha256(out_w)}  {out_w.name}\n", encoding="utf-8")

    after = {}
    if hold_yaml:
        after["holdout"] = evaluate(out_w, hold_yaml, a.imgsz, a.device, a.batch)
    if a.replay and a.replay.is_file():
        after["nuimages_val"] = evaluate(out_w, a.replay, a.imgsz, a.device, a.batch)
    print("sau:", {k: v["mAP50"] for k, v in after.items()}, flush=True)
    info.update({"train_minutes": round(train_min, 1), "before": before, "after": after, "weights": str(out_w)})
    (run / "metrics.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = [f"# Train lại từ nhãn đã duyệt — {a.tag}", "",
         f"Dự án: {', '.join(str(p) for p in a.project)}. {len(rows)} frame đã duyệt ({len(train_rows)} train / {len(hold_rows)} giữ lại theo "
         f"scene), {n_boxes} box; replay nuImages {n_replay} frame; {a.epochs} epoch, lr {a.lr}, {train_min:.0f} phút.", "",
         f"Bỏ qua: {dict(skipped) or 'không'}.", "", "| Tập | mAP50 trước | mAP50 sau | mAP50-95 trước | sau |", "|---|---|---|---|---|"]
    for k in after:
        lines.append(f"| {k} | {before[k]['mAP50']:.3f} | {after[k]['mAP50']:.3f} | {before[k].get('mAP50_95', 0):.3f} | {after[k].get('mAP50_95', 0):.3f} |")
    lines += ["", f"Trọng số: `{out_w}` (sha256 trong file .sha256). Dùng làm mặc định: đặt `detection.yoloe.weights` tới file này.",
          "Quy tắc nhận: giữ lại không tụt và nuImages val không tụt quá 0.5 điểm mAP50; không thì giữ trọng số cũ."]
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("xong:", run / "report.md", flush=True)


if __name__ == "__main__":
    main()
