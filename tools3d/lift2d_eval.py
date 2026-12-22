"""Chấm kết quả 2D → 3D (tools3d/lift2d.py) bằng bộ chấm nuScenes của run3d, trên dev / held-out như exp3d:
thô, + tinh chỉnh theo track (refine3d), và lai "BEVFusion + track ∪ box 2D → 3D ở chỗ BEVFusion không có box".

    .venv-mm3d\\Scripts\\python tools3d\\lift2d_eval.py --dataroot ..\\nuscenes --work tools3d\\work26 --lift results/lift2d/lift_mask.json ...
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


def log(out: Path, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    (out / "lift2d_eval.log").open("a", encoding="utf-8").write(line + "\n")


def hybrid(base: dict, lift: dict, radius: float = 1.5, scale: float = 0.6) -> dict:
    """Giữ mọi box của mô hình 3D; thêm box 2D → 3D (điểm × scale) khi cách tâm mọi box cùng lớp của mô hình > radius."""
    out = {}
    for tok in set(base) | set(lift):
        bs = list(base.get(tok, []))
        for b in lift.get(tok, []):
            same = [x for x in bs if x["detection_name"] == b["detection_name"]]
            if not same or min(np.hypot(x["translation"][0] - b["translation"][0], x["translation"][1] - b["translation"][1]) for x in same) > radius:
                bs.append(dict(b, detection_score=round(b["detection_score"] * scale, 4)))
        out[tok] = bs
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--work", default=str(HERE / "work26"), help="thư mục có runs_meta/bevfusion.json (kết quả 3D để lai)")
    ap.add_argument("--lift", nargs="+", required=True, help="file lift_*.json")
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "lift2d")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run3d.WORK = Path(a.work).resolve()
    nusc = run3d.load_nusc(Path(a.dataroot).resolve(), a.version)
    dev = set()
    for s in nusc.scene:
        if s["name"] in run3d.UI_SCENES:
            tok = s["first_sample_token"]
            while tok:
                dev.add(tok)
                tok = nusc.get("sample", tok)["next"]

    summary_path = a.out / "lift2d_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    def score(name: str, results: dict, extra: dict):
        row = dict(extra)
        for split, tokens in [("dev", dev), ("heldout", set(results) - dev)]:
            ev, m = run3d._eval_dict(nusc, results, f"lift_{name}_{split}", tokens)
            row[split] = dict(mAP=round(m["mean_ap"], 4), NDS=round(m["nd_score"], 4), ap=m["mean_dist_aps"],
                              tp_errors=m["tp_errors"], n_samples=len(ev.sample_tokens))  # fmt: skip
            if split == "heldout":
                row[split]["pr"] = run3d.pr_by_threshold(ev)
        summary[name] = row
        summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        log(a.out, f"{name:34s} dev {row['dev']['mAP']:.3f}/{row['dev']['NDS']:.3f}  held-out {row['heldout']['mAP']:.3f}/{row['heldout']['NDS']:.3f}")

    bev_meta = run3d.WORK / "runs_meta" / "bevfusion.json"
    bev = run3d._load_results(json.loads(bev_meta.read_text(encoding="utf-8"))["results"]) if bev_meta.is_file() else None
    scenes = None
    for lf in a.lift:
        d = json.loads(Path(lf).read_text(encoding="utf-8"))
        lift, info = d["results"], d.get("info", {})
        tag = Path(lf).stem.replace("lift_", "")
        if scenes is None:
            scenes = refine3d.scenes_from_nusc(nusc, list(lift))
        score(f"lift2d_{tag}", lift, dict(kind="lift2d", info=info))
        tracked = refine3d.refine_tracks(lift, scenes)
        score(f"lift2d_{tag}+track", tracked, dict(kind="lift2d", info=info, track=True))
        if bev is not None:
            bev_sub = {t: bev.get(t, []) for t in lift}
            if "bevfusion+track" not in summary:
                score("bevfusion+track", refine3d.refine_tracks(bev_sub, scenes), dict(kind="3d"))
            score(f"bevfusion+track+lift_{tag}", refine3d.refine_tracks(hybrid(bev_sub, lift), scenes), dict(kind="hybrid"))
    # bảng md
    lines = ["# 2D → 3D — nuScenes mAP / NDS (dev 3 scene / held-out 23 scene)", "",
             "| Cấu hình | dev mAP / NDS | held-out mAP / NDS | AP held-out: car · ped · truck · bus · cone · barrier · bike · moto · trailer · constr |", "|---|---|---|---|"]
    order = ["car", "pedestrian", "truck", "bus", "traffic_cone", "barrier", "bicycle", "motorcycle", "trailer", "construction_vehicle"]
    for name, r in summary.items():
        ap_s = " · ".join(f"{r['heldout']['ap'].get(c, 0):.2f}" for c in order)
        lines.append(f"| {name} | {r['dev']['mAP']:.3f} / {r['dev']['NDS']:.3f} | **{r['heldout']['mAP']:.3f} / {r['heldout']['NDS']:.3f}** | {ap_s} |")
    (a.out / "lift2d_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(a.out, f"đã ghi {summary_path}")


if __name__ == "__main__":
    main()
