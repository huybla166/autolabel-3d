"""SAM làm gì được cho detector 2D ngoài việc thay nó: (1) nắn lại box của YOLOE bằng box prompt, (2) chọn vật bằng một
cú bấm (point prompt) — so SAM 2.1 (đang dùng) với SAM 3 / 3.1 trên nuImages val (box 2D vẽ tay).

    python tools2d/sam_refine.py --data E:/Data/nuimages_yolo/data.yaml --model weights/yoloe-26l-multidomain-1280.pt \
        --sam sam2.1_t.pt sam2.1_l.pt weights/sam3.1_multiplex.pt --n 1000 --out results/sam_refine

Chế độ `box` (nắn box): YOLOE chạy trên ảnh, box điểm >= --conf ghép với nhãn gốc cùng lớp (IoU >= 0.5, tham lam theo
điểm). Mỗi box ghép được đưa vào SAM làm box prompt; box mới = hộp bao của mask. Đếm:
    IoU trung bình với nhãn gốc trước / sau; tỉ lệ box IoU < 0.7 trước / sau (metric WR tính box lệch IoU < 0.7 là một
    thao tác "chỉnh box"); tỉ lệ box tốt lên / xấu đi (chênh > 0.02); theo lớp; giây / ảnh.
    "có chặn": chỉ nhận box mới khi IoU(box mới, box YOLOE) >= --guard, không thì giữ box YOLOE (chống mask trượt sang
    vật khác hoặc mask rỗng).
Chế độ `point` (bấm chọn): mỗi vật trong nhãn gốc được bấm một điểm ở tâm box; box = hộp bao mask; IoU với nhãn gốc,
tỉ lệ IoU >= 0.5 / 0.7, giây / vật. SAM 3.x chỉ chạy được khi có file trọng số (gated trên Hugging Face).

Nhãn gốc nuImages là box sát vật, nên IoU ở đây đo đúng "box có khít không"; không chạy trên nuScenes (nhãn 2D là box
3D chiếu xuống). Kết quả: <out>/sam_refine.json và sam_refine.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from self_train import NU_NAMES, iou, list_images  # noqa: E402


def yolo_labels(img: Path, w: int, h: int) -> list[list[float]]:
    """Nhãn YOLO của ảnh -> [[x1,y1,x2,y2,cls]] theo pixel."""
    lp = img.parent.parent.parent / "labels" / img.parent.name / f"{img.stem}.txt"
    out = []
    if lp.exists():
        for ln in lp.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if len(v) == 5:
                c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
                out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, c])
    return out


def match(preds: list[list[float]], gts: list[list[float]], thr: float = 0.5) -> list[tuple[int, int, float]]:
    """Ghép tham lam theo điểm, cùng lớp, IoU >= thr -> [(i_pred, j_gt, iou)]."""
    used, out = set(), []
    for i in sorted(range(len(preds)), key=lambda k: -preds[k][4]):
        p = preds[i]
        best, bj = thr, -1
        for j, g in enumerate(gts):
            if j in used or int(g[4]) != int(p[5]):
                continue
            v = iou(p, g)
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used.add(bj)
            out.append((i, bj, best))
    return out


def mask_boxes(result, n: int) -> list[list[float] | None]:
    """Hộp bao của từng mask trong kết quả SAM của Ultralytics (theo thứ tự prompt); mask rỗng -> None."""
    import numpy as np

    out: list[list[float] | None] = [None] * n
    if result is None or result.masks is None:
        return out
    m = result.masks.data
    m = m.cpu().numpy() if hasattr(m, "cpu") else np.asarray(m)
    for k in range(min(n, len(m))):
        ys, xs = np.where(m[k] > 0.5)
        if len(xs) == 0:
            continue
        out[k] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
    return out


def summarize(rows: list[dict], key_before: str, key_after: str) -> dict:
    """rows: {cls, before, after(None nếu giữ nguyên)}; thống kê IoU trước / sau."""
    n = len(rows)
    if n == 0:
        return {}
    b = [r[key_before] for r in rows]
    a = [r[key_after] if r[key_after] is not None else r[key_before] for r in rows]
    return {
        "boxes": n,
        "iou_mean_before": round(sum(b) / n, 4),
        "iou_mean_after": round(sum(a) / n, 4),
        "below_0.7_before": round(sum(v < 0.7 for v in b) / n, 4),
        "below_0.7_after": round(sum(v < 0.7 for v in a) / n, 4),
        "below_0.5_after": round(sum(v < 0.5 for v in a) / n, 4),
        "improved": round(sum(y - x > 0.02 for x, y in zip(b, a, strict=True)) / n, 4),
        "worsened": round(sum(x - y > 0.02 for x, y in zip(b, a, strict=True)) / n, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="data.yaml của nuImages YOLO (lấy thư mục val)")
    ap.add_argument("--model", default="weights/yoloe-26l-multidomain-1280.pt", help="detector YOLOE (chế độ box)")
    ap.add_argument("--sam", nargs="+", default=["sam2.1_t.pt"], help="trọng số SAM theo Ultralytics (sam2.1_t.pt, sam2.1_l.pt, sam3.pt, sam3.1_multiplex.pt)")
    ap.add_argument("--mode", choices=["box", "point", "both"], default="both")
    ap.add_argument("--n", type=int, default=1000, help="số ảnh val (ngẫu nhiên, seed 0)")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--guard", type=float, default=0.5, help="chỉ nhận box SAM khi IoU với box YOLOE >= ngưỡng này")
    ap.add_argument("--max-per-image", type=int, default=30, help="tối đa số prompt mỗi ảnh (SAM 3 tốn VRAM)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sam_refine")
    ap.add_argument("--smoke", action="store_true", help="20 ảnh")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    import cv2
    import yaml

    d = yaml.safe_load(Path(a.data).read_text(encoding="utf-8"))
    base = Path(d.get("path") or Path(a.data).parent)
    if not base.is_dir():  # data.yaml ghi ổ đĩa cũ (D:/ -> E:/): lấy thư mục chứa data.yaml
        base = Path(a.data).parent
    val_dir = base / d["val"]
    imgs = list_images(val_dir)
    random.Random(0).shuffle(imgs)
    imgs = imgs[: 20 if a.smoke else a.n]
    print(f"{len(imgs)} ảnh val từ {val_dir}", flush=True)

    sizes = {}
    gts = {}
    for p in imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        sizes[p] = (w, h)
        gts[p] = yolo_labels(p, w, h)

    results: dict = {"images": len(imgs), "conf": a.conf, "guard": a.guard, "by_sam": {}}
    prev = a.out / "sam_refine.json"
    if prev.is_file():
        old = json.loads(prev.read_text(encoding="utf-8"))
        if old.get("images") == len(imgs) and old.get("conf") == a.conf:
            results["by_sam"] = old.get("by_sam", {})

    # YOLOE một lần cho mọi ảnh (chế độ box)
    preds: dict[Path, list[list[float]]] = {}
    if a.mode in ("box", "both"):
        from ultralytics import YOLOE

        det = YOLOE(a.model)
        t0 = time.perf_counter()
        for p in imgs:
            r = det.predict(str(p), imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
            bx = r.boxes
            preds[p] = [[*map(float, b), float(s), int(c)] for b, s, c in zip(bx.xyxy.tolist(), bx.conf.tolist(), bx.cls.tolist(), strict=True)]
        results["yoloe_seconds_per_image"] = round((time.perf_counter() - t0) / len(imgs), 3)
        matched = {p: match(preds[p], gts[p]) for p in imgs}
        results["matched_boxes"] = sum(len(v) for v in matched.values())
        results["gt_boxes"] = sum(len(v) for v in gts.values())

    from ultralytics import SAM

    for sam_path in a.sam:
        name = Path(sam_path).stem
        if name in results["by_sam"] and all(k in results["by_sam"][name] for k in (["box"] if a.mode == "box" else ["point"] if a.mode == "point" else ["box", "point"])):
            print(name, "đã có, bỏ qua", flush=True)
            continue
        if not Path(sam_path).is_file() and not sam_path.startswith("sam2"):
            print(f"{sam_path}: không thấy file (SAM 3.x phải tải tay từ Hugging Face), bỏ qua", flush=True)
            results["by_sam"][name] = {"missing": True}
            continue
        sam = SAM(sam_path)
        entry = results["by_sam"].setdefault(name, {})

        if a.mode in ("box", "both") and "box" not in entry:
            rows_raw, rows_guard = [], []
            t0, n_prompt = time.perf_counter(), 0
            for p in imgs:
                pairs = matched[p][: a.max_per_image]
                if not pairs:
                    continue
                boxes = [preds[p][i][:4] for i, _, _ in pairs]
                try:
                    res = sam(str(p), bboxes=boxes, device=a.device, verbose=False)[0]
                except Exception as e:  # noqa: BLE001 — một ảnh lỗi không làm hỏng cả phép đo
                    print(f"{name} lỗi ở {p.name}: {e}", flush=True)
                    continue
                n_prompt += len(boxes)
                new = mask_boxes(res, len(boxes))
                for (i, j, v0), nb in zip(pairs, new, strict=True):
                    g = gts[p][j]
                    cls = NU_NAMES[int(g[4])]
                    v1 = iou(nb, g) if nb is not None else None
                    rows_raw.append({"cls": cls, "before": v0, "after": v1})
                    ok = nb is not None and iou(nb, preds[p][i]) >= a.guard
                    rows_guard.append({"cls": cls, "before": v0, "after": v1 if ok else None})
            sec = time.perf_counter() - t0
            per_cls = {}
            for c in sorted({r["cls"] for r in rows_guard}):
                per_cls[c] = summarize([r for r in rows_guard if r["cls"] == c], "before", "after")
            entry["box"] = {
                "raw": summarize(rows_raw, "before", "after"),
                "guarded": summarize(rows_guard, "before", "after"),
                "per_class_guarded": per_cls,
                "prompts": n_prompt,
                "seconds_per_image": round(sec / max(len(imgs), 1), 3),
                "seconds_per_box": round(sec / max(n_prompt, 1), 4),
            }
            print(name, "box:", entry["box"]["guarded"], flush=True)

        if a.mode in ("point", "both") and "point" not in entry:
            rows = []
            t0, n_pt = time.perf_counter(), 0
            for p in imgs:
                g_all = gts[p][: a.max_per_image]
                if not g_all:
                    continue
                pts = [[(g[0] + g[2]) / 2, (g[1] + g[3]) / 2] for g in g_all]
                try:
                    res = sam(str(p), points=pts, labels=[1] * len(pts), device=a.device, verbose=False)[0]
                except Exception as e:  # noqa: BLE001
                    print(f"{name} lỗi ở {p.name}: {e}", flush=True)
                    continue
                n_pt += len(pts)
                new = mask_boxes(res, len(pts))
                for g, nb in zip(g_all, new, strict=True):
                    rows.append({"cls": NU_NAMES[int(g[4])], "iou": iou(nb, g) if nb is not None else 0.0})
            sec = time.perf_counter() - t0
            n = max(len(rows), 1)
            per_cls = defaultdict(list)
            for r in rows:
                per_cls[r["cls"]].append(r["iou"])
            entry["point"] = {
                "objects": len(rows),
                "iou_mean": round(sum(r["iou"] for r in rows) / n, 4),
                "iou_ge_0.5": round(sum(r["iou"] >= 0.5 for r in rows) / n, 4),
                "iou_ge_0.7": round(sum(r["iou"] >= 0.7 for r in rows) / n, 4),
                "per_class_iou_mean": {c: round(sum(v) / len(v), 4) for c, v in sorted(per_cls.items())},
                "seconds_per_object": round(sec / max(n_pt, 1), 4),
            }
            print(name, "point:", {k: v for k, v in entry["point"].items() if k != "per_class_iou_mean"}, flush=True)
        (a.out / "sam_refine.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    (a.out / "sam_refine.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    write_md(results, a.out / "sam_refine.md")
    print("xong:", a.out, flush=True)


def write_md(r: dict, path: Path) -> None:
    lines = [f"# SAM nắn box và bấm chọn — nuImages val {r['images']} ảnh (YOLOE conf ≥ {r['conf']}, chặn IoU ≥ {r['guard']})", ""]
    if any("box" in v for v in r["by_sam"].values()):
        lines += ["## Nắn box của YOLOE bằng box prompt", "",
              (f"Box YOLOE ghép được nhãn gốc: {r.get('matched_boxes')} / {r.get('gt_boxes')} vật. "
               f"\"IoU < 0.7\" = tỉ lệ box bị tính là một thao tác chỉnh box trong metric WR."), "",
              "| SAM | IoU TB trước → sau | IoU < 0.7 trước → sau | tốt lên | xấu đi | IoU < 0.5 sau | s / ảnh | s / box |",
              "|---|---|---|---|---|---|---|---|"]
        for name, v in r["by_sam"].items():
            if "box" not in v:
                continue
            g, raw = v["box"]["guarded"], v["box"]["raw"]
            lines.append(f"| {name} | {g['iou_mean_before']:.3f} → {g['iou_mean_after']:.3f} (không chặn {raw['iou_mean_after']:.3f}) | "
                     f"{g['below_0.7_before']:.1%} → {g['below_0.7_after']:.1%} (không chặn {raw['below_0.7_after']:.1%}) | "
                     f"{g['improved']:.1%} | {g['worsened']:.1%} | {g['below_0.5_after']:.1%} | {v['box']['seconds_per_image']} | {v['box']['seconds_per_box']} |")
        lines.append("")
        for name, v in r["by_sam"].items():
            if "box" not in v:
                continue
            lines += [f"Theo lớp ({name}, có chặn): " + "; ".join(f"{c} {s['iou_mean_before']:.3f}→{s['iou_mean_after']:.3f} (IoU<0.7 {s['below_0.7_before']:.0%}→{s['below_0.7_after']:.0%}, n={s['boxes']})"
                                                           for c, s in v["box"]["per_class_guarded"].items()), ""]
    if any("point" in v for v in r["by_sam"].values()):
        lines += ["## Bấm một điểm ở tâm vật (chọn vật)", "", "| SAM | IoU TB | IoU ≥ 0.5 | IoU ≥ 0.7 | s / vật |", "|---|---|---|---|---|"]
        for name, v in r["by_sam"].items():
            if "point" not in v:
                continue
            p = v["point"]
            lines.append(f"| {name} | {p['iou_mean']:.3f} | {p['iou_ge_0.5']:.1%} | {p['iou_ge_0.7']:.1%} | {p['seconds_per_object']} |")
        lines.append("")
    missing = [n for n, v in r["by_sam"].items() if v.get("missing")]
    if missing:
        lines.append(f"Chưa có trọng số: {', '.join(missing)}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
