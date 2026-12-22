"""Thử cách ghép track 3D trong refine3d.build_tracks: tham lam (mặc định, kiểu CenterPoint) / Hungarian / ghép hai
lượt kiểu ByteTrack (box điểm >= 0.3 trước). Chấm mAP / NDS (dev 3 scene + held-out) và đổi ID so với nhãn gốc.

    .venv-mm3d\\Scripts\\python tools3d\\exp_track_assign.py --dataroot ..\\v1.0-trainval

Dùng dự đoán đã có trong tools3d/work (không suy luận lại, không cần GPU). Kết quả: eval/results/track_assign.json + in bảng.
Đổi ID: ở điểm >= 0.3, mỗi vật GT (instance) ghép với box cùng lớp gần nhất (tâm < 2 m, ghép tham lam theo khoảng cách);
đếm số lần tracking_id của box ghép với cùng một vật đổi giữa hai lần được thấy liên tiếp.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refine3d  # noqa: E402
import run3d  # noqa: E402

SETS = {
    "assign": {
        "greedy (mặc định)": dict(assign="greedy", high=None),
        "hungarian": dict(assign="hungarian", high=None),
        "hungarian, 2 lượt": dict(assign="hungarian", high=0.3),
    },
    # số keyframe (0,5 s mỗi keyframe) một track được chờ khi vật bị che / detector sót trước khi bị cắt
    "gap": {f"chờ {g} keyframe" + (" (mặc định)" if g == 3 else ""): dict(max_gap=g) for g in (1, 2, 3, 5, 8)},
    "gap2": {f"chờ {g} keyframe": dict(max_gap=g) for g in (12, 16, 24)},
}


def gt_by_sample(nusc, tokens):
    from nuscenes.eval.detection.utils import category_to_detection_name

    out = {}
    for t in tokens:
        boxes = []
        for a in nusc.get("sample", t)["anns"]:
            ann = nusc.get("sample_annotation", a)
            name = category_to_detection_name(ann["category_name"])
            if name and ann["num_lidar_pts"] + ann["num_radar_pts"] > 0:
                boxes.append((ann["instance_token"], name, np.array(ann["translation"][:2])))
        out[t] = boxes
    return out


def id_switches(results, gts, scenes, thr=0.3, dist=2.0):
    sw = matched = n_gt = 0
    for samples in scenes.values():
        last: dict[str, str] = {}
        for tok, _ in samples:
            gt = gts.get(tok, [])
            n_gt += len(gt)
            preds = [b for b in results.get(tok, []) if b["detection_score"] >= thr and "tracking_id" in b]
            pairs = []
            for gi, (_, name, xy) in enumerate(gt):
                for pi, b in enumerate(preds):
                    if b["detection_name"] == name:
                        d = float(np.hypot(*(np.array(b["translation"][:2]) - xy)))
                        if d < dist:
                            pairs.append((d, gi, pi))
            ug, up = set(), set()
            for d, gi, pi in sorted(pairs):
                if gi in ug or pi in up:
                    continue
                ug.add(gi)
                up.add(pi)
                inst, tid = gt[gi][0], preds[pi]["tracking_id"]
                matched += 1
                if inst in last and last[inst] != tid:
                    sw += 1
                last[inst] = tid
    return dict(id_switches=sw, matched=matched, n_gt=n_gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", type=Path, required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--out", type=Path, default=HERE.parent / "eval" / "results" / "track_assign.json")
    ap.add_argument("--set", choices=list(SETS), default="assign")
    a = ap.parse_args()
    nusc = run3d.load_nusc(a.dataroot, a.version)
    base = {}
    for name in run3d.ENSEMBLE4:
        run = run3d._run_info(name)
        if run and "error" not in run:
            base[name] = run3d._load_results(run["results"])
    _, lidar = run3d._derived_models(None, base)
    tokens = list(next(iter(lidar.values())))
    scenes = refine3d.scenes_from_nusc(nusc, tokens)
    ui = set()
    for s in nusc.scene:
        if s["name"] in run3d.UI_SCENES:
            t = s["first_sample_token"]
            while t:
                ui.add(t)
                t = nusc.get("sample", t)["next"]
    dev, held = ui & set(tokens), set(tokens) - ui
    gts = gt_by_sample(nusc, tokens)
    print(f"{len(scenes)} scene, {len(tokens)} keyframe (dev {len(dev)}, held-out {len(held)})", flush=True)
    inputs = {"CenterPoint voxel": lidar["centerpoint_voxel"],
              "Gộp 4 mô hình LiDAR": refine3d.fuse({m: lidar[m] for m in run3d.ENSEMBLE4 if m in lidar}, min_score=0.01)}  # fmt: skip
    res = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
    for src, raw in inputs.items():
        for vname, kw in SETS[a.set].items():
            key = f"{src} + track | {vname}"
            if key in res:
                continue
            t0 = time.time()
            out = refine3d.refine_tracks(raw, scenes, **kw)
            t_track = time.time() - t0
            r = dict(track_sec=round(t_track, 2), **id_switches(out, gts, scenes))
            for split, toks in (("dev", dev), ("heldout", held)):
                tag = f"ta_{abs(hash(key)) % 10**8}_{split}"
                r[split] = run3d._brief(run3d._eval_dict(nusc, out, tag, toks)[1])
            res[key] = r
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{key:55s} dev {r['dev']['mAP']:.4f}/{r['dev']['NDS']:.4f}  held-out {r['heldout']['mAP']:.4f}/"
                  f"{r['heldout']['NDS']:.4f}  đổi ID {r['id_switches']} / {r['matched']} ghép  ({t_track:.1f}s)", flush=True)  # fmt: skip
    print("Ghi", a.out)


if __name__ == "__main__":
    main()
