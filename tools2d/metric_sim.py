"""Metric sản phẩm 2D (docs/metric-danh-gia.md, mục 1–2, 7): mô phỏng người duyệt trên nuImages val (box 2D vẽ tay) với
detector mặc định + QA Agent, đếm thao tác người phải làm, tải kiểm tra và lỗi lọt; vẽ đường đánh đổi qua các mức ngưỡng rủi ro.

    python tools2d/metric_sim.py --data E:/Data/nuimages_yolo/data.yaml --n 2000 --out results/metric_sim

Mỗi ảnh: detector -> gộp box trùng (fuse_detections, như DetectorEnsemble của sản phẩm; bắt buộc khi tiles / tta_flip vì
các lượt ô / lật trả box trùng) -> cache theo ảnh trong <out>/cache -> box giữ (>= min_score) / gợi ý (suggest_min_score..min_score)
như pipeline.py -> QA Agent (không LiDAR, không sweep: chỉ độ tự tin + hình học) -> risk từng box. Người duyệt "chuẩn":
  - box mức medium / high: xem, quyết định theo nhãn gốc: ghép (cùng lớp, IoU >= 0.5) thì giữ (IoU < 0.7 tính một thao tác
    "chỉnh box"); ghép khác lớp -> "đổi lớp"; không ghép -> "xoá".
  - box mức low: duyệt theo lô, không xem: box sai (không ghép / sai lớp) lọt qua = "lỗi lọt"; box lệch (IoU < 0.7) lọt
    riêng ("lệch box lọt", không tính vào lỗi lọt theo định nghĩa).
  - gợi ý: người xem (tính vào tải kiểm tra); gợi ý trùng một vật chưa có box đúng -> "nhận gợi ý" (rẻ hơn vẽ, đếm riêng,
    không tính là vẽ thêm).
  - vật thật chưa có box đúng và không nhận được từ gợi ý -> "vẽ thêm"; nếu không box / gợi ý nào chạm tới (IoU >= 0.3)
    -> cũng là "vật sót không được nhắc" (lỗi lọt).
Mỗi vật thật tối đa một thao tác. W_tay = số vật thật. WR = 1 − W_công cụ / W_tay.
Tải kiểm tra = (box medium + high + gợi ý) / (box giữ + gợi ý). Lỗi lọt = (box sai lọt + vật sót không nhắc) / số vật thật.
Đường đánh đổi: tính lại mức từ risk đã chấm với các cặp ngưỡng (medium, high) ở --levels; mặc định theo config.
Thử biến thể detector mà không sửa config: --set detection.score_threshold=0.05 --set detection.yoloe.tiles=2 ... (mỗi
biến thể dùng --out riêng vì cache theo ảnh). Vật sót không nhắc được tách theo chiều cao box (px) để biết lọt ở đâu.
Kết quả: <out>/metric_sim.json, metric_sim.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from self_train import NU_NAMES, iou, list_images  # noqa: E402

MATCH_IOU, EDIT_IOU, TOUCH_IOU = 0.5, 0.7, 0.3
SIZE_BUCKETS = ((0, 16), (16, 32), (32, 64), (64, 128), (128, 10**9))  # chiều cao box vật thật, px


def size_bucket(bbox: list[float]) -> str:
    h = bbox[3] - bbox[1]
    for lo, hi in SIZE_BUCKETS:
        if lo <= h < hi:
            return f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
    return "?"


def set_config(config, assignments: list[str]) -> None:
    """--set a.b.c=giá_trị trên config pydantic (kiểu lấy theo giá trị hiện có: bool / int / float / str / None)."""
    for item in assignments:
        key, _, raw = item.partition("=")
        obj, parts = config, key.split(".")
        for part in parts[:-1]:
            obj = getattr(obj, part)
        cur = getattr(obj, parts[-1])
        raw = raw.strip()
        if raw.lower() in ("none", "null"):
            val = None
        elif isinstance(cur, bool):
            val = raw.lower() in ("1", "true", "yes")
        elif isinstance(cur, int):
            val = int(raw)
        elif isinstance(cur, float) or cur is None:
            val = float(raw)
        else:
            val = raw
        setattr(obj, parts[-1], val)


def yolo_labels(img: Path, w: int, h: int) -> list[dict]:
    lp = img.parent.parent.parent / "labels" / img.parent.name / f"{img.stem}.txt"
    out = []
    if lp.exists():
        for ln in lp.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if len(v) == 5:
                c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
                out.append({"bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
                            "label": NU_NAMES[c].replace(" ", "_")})  # fmt: skip
    return out


def match_boxes(boxes: list[dict], gts: list[dict]) -> list[tuple[int | None, float, bool]]:
    """Mỗi box (theo thứ tự điểm giảm dần) -> (chỉ số vật thật, IoU, cùng lớp). Tham lam: mỗi vật thật nhận một box."""
    used: set[int] = set()
    out = []
    for b in sorted(range(len(boxes)), key=lambda k: -boxes[k]["score"]):
        best, bj = MATCH_IOU, -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(boxes[b]["bbox"], g["bbox"])
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used.add(bj)
            out.append((bj, best, gts[bj]["label"] == boxes[b]["label"]))
        else:
            out.append((None, 0.0, False))
    order = sorted(range(len(boxes)), key=lambda k: -boxes[k]["score"])
    res: list = [None] * len(boxes)
    for k, r in zip(order, out, strict=True):
        res[k] = r
    return res


def simulate(frames: list[dict], medium: float, high: float) -> dict:
    """frames: [{gts, boxes:[{bbox,label,score,risk}], suggestions:[{bbox,label,score}]}] -> tổng các đếm."""
    c: Counter = Counter()
    per_cls: dict[str, Counter] = defaultdict(Counter)
    per_size: dict[str, Counter] = defaultdict(Counter)
    for f in frames:
        gts, boxes, sugg = f["gts"], f["boxes"], f["suggestions"]
        c["gt"] += len(gts)
        c["boxes"] += len(boxes)
        c["suggestions"] += len(sugg)
        for g in gts:
            per_cls[g["label"]]["gt"] += 1
            per_size[size_bucket(g["bbox"])]["gt"] += 1
        m = match_boxes(boxes, gts)
        covered: dict[int, bool] = {}  # vật thật -> đã có box đúng (sau duyệt)
        touched: set[int] = set()
        for b, (j, v, same) in zip(boxes, m, strict=True):
            level = "high" if b["risk"] >= high else "medium" if b["risk"] >= medium else "low"
            c[f"level_{level}"] += 1
            if j is not None:
                touched.add(j)
            if level == "low":  # duyệt theo lô, không xem
                if j is None or not same:
                    c["leak_wrong_box"] += 1
                    if j is not None:
                        per_cls[gts[j]["label"]]["leak"] += 1
                    else:
                        per_cls[b["label"]]["leak"] += 1
                else:
                    covered[j] = True
                    if v < EDIT_IOU:
                        c["leak_loose_box"] += 1
                continue
            c["looked"] += 1
            if j is None:
                c["act_delete"] += 1
                per_cls[b["label"]]["delete"] += 1
            elif not same:
                c["act_change_class"] += 1
                per_cls[gts[j]["label"]]["change_class"] += 1
                covered[j] = True
            else:
                covered[j] = True
                if v < EDIT_IOU:
                    c["act_edit_box"] += 1
                    per_cls[gts[j]["label"]]["edit_box"] += 1
        # gợi ý: người xem từng cái; nhận khi trùng vật chưa có box đúng
        for s in sugg:
            c["looked"] += 1
            best, bj = MATCH_IOU, -1
            for j, g in enumerate(gts):
                v = iou(s["bbox"], g["bbox"])
                if v >= TOUCH_IOU:
                    touched.add(j)
                if j not in covered and g["label"] == s["label"] and v >= best:
                    best, bj = v, j
            if bj >= 0:
                covered[bj] = True
                c["act_accept_suggestion"] += 1
                per_cls[gts[bj]["label"]]["accept"] += 1
        for j, g in enumerate(gts):
            if j in covered:
                continue
            c["act_add_box"] += 1
            per_cls[g["label"]]["add"] += 1
            per_size[size_bucket(g["bbox"])]["add"] += 1
            if j not in touched:
                c["leak_missed_unhinted"] += 1
                per_cls[g["label"]]["unhinted"] += 1
                per_size[size_bucket(g["bbox"])]["unhinted"] += 1
    for k in ("level_low", "level_medium", "level_high", "looked", "act_delete", "act_change_class", "act_edit_box",
              "act_accept_suggestion", "act_add_box", "leak_wrong_box", "leak_loose_box", "leak_missed_unhinted"):
        c.setdefault(k, 0)
    work = c["act_add_box"] + c["act_delete"] + c["act_change_class"] + c["act_edit_box"]
    gt, machine = max(c["gt"], 1), max(c["boxes"] + c["suggestions"], 1)
    return {
        "medium": medium, "high": high, **dict(c),
        "work": work,
        "WR": round(1 - work / gt, 4),
        "WR_with_accept": round(1 - (work + c["act_accept_suggestion"]) / gt, 4),
        "review_load": round(c["looked"] / machine, 4),
        "leak_rate": round((c["leak_wrong_box"] + c["leak_missed_unhinted"]) / gt, 4),
        "leak_loose_rate": round(c["leak_loose_box"] / gt, 4),
        "per_class": {k: dict(v) for k, v in sorted(per_cls.items())},
        "per_size": {k: dict(per_size[k]) for k in (f"{lo}-{hi}" if hi < 10**9 else f"{lo}+" for lo, hi in SIZE_BUCKETS)
                     if k in per_size},  # fmt: skip
    }


def run_detector(a, imgs: list[Path], config) -> list[dict]:
    """Detector + QA cho từng ảnh; cache JSON theo ảnh (đổi mô hình thì đổi --out)."""
    import cv2

    from src.agents.graph import qa_agent
    from src.models.schemas import LabelObject
    from src.services.detectors import build_detector, detector_classes, fuse_detections
    from src.services.pipeline import suggest_boxes

    cache = a.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    det = None
    frames = []
    t0, n_run = time.perf_counter(), 0
    for i, p in enumerate(imgs):
        cf = cache / f"{p.stem}.json"
        if cf.is_file():
            frames.append(json.loads(cf.read_text(encoding="utf-8")))
            continue
        if det is None:
            det = build_detector("yoloe", config)
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        dets = det.detect([p])[0]
        dets = fuse_detections({"yoloe": dets}, config.detection.fusion_iou, {"yoloe": detector_classes("yoloe", config)})
        dcfg = config.detection
        dets = [d for d in dets if d.score >= dcfg.score_threshold]
        kept = sorted((d for d in dets if dcfg.keep(d.label, d.score)), key=lambda d: -d.score)
        sugg = suggest_boxes(dets, kept, lambda d: dcfg.keep(d.label, d.score), config)
        objects = [LabelObject(object_id=str(k + 1), bbox=d.bbox, label=d.label, score=d.score, models=d.models,
                               alternatives=d.alternatives) for k, d in enumerate(kept)]  # fmt: skip
        state = qa_agent.invoke({"config": config, "image_size": (w, h), "intrinsic": [[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]],
                                 "key_timestamp": 0, "objects": objects, "sweeps": {}, "weak_key": [], "carried": [],
                                 "lidar_uv": None, "lidar_depth": None})  # fmt: skip
        boxes = [{"bbox": o.bbox, "label": o.label, "score": o.score, "risk": o.qa.risk if o.qa else 0.0,
                  "level": o.qa.level if o.qa else "low", "issues": [i.code for i in o.qa.issues] if o.qa else []}
                 for o in state["reviewed"]]  # fmt: skip
        fr = {"image": p.name, "gts": yolo_labels(p, w, h), "boxes": boxes,
              "suggestions": [{"bbox": s.bbox, "label": s.label, "score": s.score} for s in sugg]}  # fmt: skip
        cf.write_text(json.dumps(fr, ensure_ascii=False), encoding="utf-8")
        frames.append(fr)
        n_run += 1
        if n_run % 100 == 0:
            print(f"{i + 1}/{len(imgs)} ảnh, {(time.perf_counter() - t0) / n_run:.2f} s / ảnh", flush=True)
    if n_run:
        (a.out / "detect_time.json").write_text(json.dumps({"images": n_run, "seconds_per_image": round((time.perf_counter() - t0) / n_run, 3)}), encoding="utf-8")
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="data.yaml nuImages YOLO")
    ap.add_argument("--config", default=str(ROOT / "configs" / "autolabel.yaml"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--levels", default="0.10,0.30;0.17,0.40;0.25,0.50;0.35,0.60",
                    help="các cặp ngưỡng medium,high cho đường đánh đổi (ngưỡng config luôn được thêm)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "metric_sim")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                    help="ghi đè config, ví dụ detection.score_threshold=0.05, detection.yoloe.tiles=2")
    ap.add_argument("--tag", default="", help="tên biến thể ghi vào kết quả")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    import yaml

    from src.models.qa_config import load_autolabel_config

    config = load_autolabel_config(a.config)
    set_config(config, a.set)
    d = yaml.safe_load(Path(a.data).read_text(encoding="utf-8"))
    base = Path(d.get("path") or Path(a.data).parent)
    if not base.is_dir():
        base = Path(a.data).parent
    imgs = list_images(base / d["val"])
    random.Random(0).shuffle(imgs)
    imgs = imgs[: 20 if a.smoke else a.n]
    print(f"{len(imgs)} ảnh val; detector {config.detection.yoloe.weights}; ngưỡng giữ {config.detection.min_score}, "
          f"gợi ý từ {config.detection.suggest_min_score}", flush=True)
    frames = run_detector(a, imgs, config)

    lv = config.qa.risk.levels
    pairs = [(float(lv.medium), float(lv.high))]
    for part in a.levels.split(";"):
        m, h = (float(x) for x in part.split(","))
        if (m, h) not in pairs:
            pairs.append((m, h))
    rows = [simulate(frames, m, h) for m, h in pairs]
    tf = a.out / "detect_time.json"
    results = {"images": len(frames), "tag": a.tag, "overrides": a.set, "weights": config.detection.yoloe.weights,
               "score_threshold": config.detection.score_threshold, "min_score": config.detection.min_score,
               "suggest_min_score": config.detection.suggest_min_score, "tiles": config.detection.yoloe.tiles,
               "seconds_per_image": json.loads(tf.read_text(encoding="utf-8"))["seconds_per_image"] if tf.is_file() else None,
               "config_levels": [pairs[0][0], pairs[0][1]], "rows": rows}  # fmt: skip
    (a.out / "metric_sim.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    write_md(results, a.out / "metric_sim.md")
    r0 = rows[0]
    print(f"ngưỡng config: WR {r0['WR']:.1%}, tải kiểm tra {r0['review_load']:.1%}, lỗi lọt {r0['leak_rate']:.1%}", flush=True)
    print("xong:", a.out, flush=True)


def write_md(r: dict, path: Path) -> None:
    rows = r["rows"]
    tag = f" — biến thể `{r['tag']}`" if r.get("tag") else ""
    ov = (" Ghi đè: " + ", ".join(r["overrides"]) + ".") if r.get("overrides") else ""
    sec = f" Detector {r['seconds_per_image']} s / ảnh." if r.get("seconds_per_image") else ""
    lines = [f"# Metric sản phẩm 2D — nuImages val {r['images']} ảnh, detector `{Path(r['weights']).name}`{tag}", "",
         f"Ngưỡng detector {r.get('score_threshold', '')}, giữ box {r['min_score']}, gợi ý từ {r['suggest_min_score']}, tiles {r.get('tiles', 1)}.{ov}{sec} "
         f"Ngưỡng rủi ro của config: medium ≥ {r['config_levels'][0]}, "
         f"high ≥ {r['config_levels'][1]} (dòng đầu). Định nghĩa: docs/metric-danh-gia.md.", "",
         "| Ngưỡng medium / high | Box xem (medium+high) | Gợi ý | Tải kiểm tra | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Thao tác / vật thật | **WR** | Box sai lọt | Vật sót không nhắc | **Lỗi lọt** | Lệch box lọt |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        lines.append(f"| {x['medium']} / {x['high']} | {x['level_medium'] + x['level_high']} / {x['boxes']} | {x['suggestions']} | "
                 f"{x['review_load']:.1%} | {x['act_add_box']} | {x['act_delete']} | {x['act_change_class']} | {x['act_edit_box']} | "
                 f"{x['act_accept_suggestion']} | {x['work']} / {x['gt']} | **{x['WR']:.1%}** | {x['leak_wrong_box']} | "
                 f"{x['leak_missed_unhinted']} | **{x['leak_rate']:.1%}** | {x['leak_loose_rate']:.1%} |")
    x = rows[0]
    lines += ["", "Theo lớp (ngưỡng config): vật thật · vẽ thêm · xoá · đổi lớp · chỉnh box · lọt", "",
          "| Lớp | Vật thật | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Lỗi lọt |", "|---|---|---|---|---|---|---|---|"]
    for cls, v in x["per_class"].items():
        lines.append(f"| {cls} | {v.get('gt', 0)} | {v.get('add', 0)} | {v.get('delete', 0)} | {v.get('change_class', 0)} | "
                 f"{v.get('edit_box', 0)} | {v.get('accept', 0)} | {v.get('leak', 0) + v.get('unhinted', 0)} |")
    if x.get("per_size"):
        lines += ["", "Theo chiều cao box vật thật (px, ngưỡng config): vật sót không nhắc là phần lỗi lọt detector không thấy", "",
              "| Cao (px) | Vật thật | Vẽ thêm | Vật sót không nhắc | % vật sót không nhắc |", "|---|---|---|---|---|"]
        for k, v in x["per_size"].items():
            g = max(v.get("gt", 0), 1)
            lines.append(f"| {k} | {v.get('gt', 0)} | {v.get('add', 0)} | {v.get('unhinted', 0)} | {v.get('unhinted', 0) / g:.1%} |")
    lines += ["", "WR = 1 − (vẽ thêm + xoá + đổi lớp + chỉnh box) / vật thật; nhận gợi ý không tính là thao tác sửa (cột "
          "WR_with_accept trong JSON tính cả). Tải kiểm tra = (box medium + high + gợi ý) / (box giữ + gợi ý). "
          "Lỗi lọt = (box sai trong nhóm low + vật sót không box / gợi ý nào chạm tới) / vật thật."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
