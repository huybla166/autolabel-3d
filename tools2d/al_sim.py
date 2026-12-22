"""Mô phỏng active learning cho detector 2D (YOLOE-26L, nuImages): với cùng một ngân sách gán nhãn, chọn frame
"nhắm lớp yếu + đa dạng" có nâng được các lớp yếu hơn chọn ngẫu nhiên không?

    python tools2d/al_sim.py --data D:/Data/nuimages_yolo/data.yaml --out D:/.../results/al_sim
    python tools2d/al_sim.py --data ... --out ... --smoke      # chạy thử cả luồng trong vài phút

Cách mô phỏng (nhãn nuImages train đóng vai "người gán nhãn": chỉ được dùng nhãn của frame đã chọn):
    vòng 0   chọn ngẫu nhiên --seed-size frame (chung cho mọi chiến lược), fine-tune toàn mạng từ trọng số gốc
    vòng k   mỗi chiến lược chọn thêm --add frame từ phần chưa gán nhãn, rồi train lại TỪ ĐẦU trên tập đã chọn
             (cùng cấu hình, cùng số epoch) và chấm trên toàn bộ nuImages val
    random   chọn ngẫu nhiên
    weak     chạy mô hình của vòng trước trên --candidates frame chưa gán nhãn (cả 6 camera), chấm điểm từng frame:
               - mỗi box dự đoán: trọng số lớp (lớp có AP50 val càng thấp càng nặng) x độ không chắc của điểm tin cậy
               - cộng thêm khi hai box khác lớp chồng lên nhau (IoU > 0.7): dấu hiệu nhầm lớp trailer / truck / car
             rồi lấy từ điểm cao xuống, có trần cho mỗi chuyến xe (log) và mỗi camera để tập chọn không dồn một chỗ

Kết quả trong --out: summary.json, summary.md (bảng AP theo vòng), sets/*.txt (danh sách frame từng vòng),
al_sim.status (tiến độ). Chạy lại được: bước nào xong thì bỏ qua.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

CAM_RE = re.compile(r"^(?P<log>.+?)__(?P<cam>CAM_[A-Z_]+)__")
STRATEGIES = ("random", "weak")


def status(out: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(out / "al_sim.status", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_stem(stem: str) -> tuple[str, str]:
    """(log, camera) từ tên file nuImages: <log>__CAM_XXX__<timestamp>."""
    m = CAM_RE.match(stem)
    return (m["log"], m["cam"]) if m else (stem, "?")


def label_counts(label_dir: Path, stems: list[str], n_cls: int) -> list[int]:
    c = [0] * n_cls
    for s in stems:
        p = label_dir / f"{s}.txt"
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    c[int(ln.split()[0])] += 1
    return c


def class_weights(ap50: dict[str, float], names: list[str]) -> list[float]:
    """Lớp càng yếu trên val càng nặng: (1 - AP50)^2, chuẩn hoá để lớp yếu nhất = 1."""
    raw = [(1.0 - ap50.get(n, 0.0)) ** 2 for n in names]
    top = max(raw) or 1.0
    return [r / top for r in raw]


def image_score(boxes: list[tuple[float, float, float, float]], cls: list[int], conf: list[float], w: list[float],
                top_k: int = 5, iou_thr: float = 0.7) -> float:  # fmt: skip
    """Điểm ưu tiên gán nhãn của một frame từ các box dự đoán (conf >= ngưỡng thấp)."""
    per_box = sorted((w[c] * (0.3 + 0.7 * (1.0 - abs(2.0 * p - 1.0))) for c, p in zip(cls, conf)), reverse=True)
    score = sum(per_box[:top_k])
    n = min(len(boxes), 60)  # dự đoán đã xếp theo conf giảm dần
    for i in range(n):
        ax1, ay1, ax2, ay2 = boxes[i]
        for j in range(i + 1, n):
            if cls[i] == cls[j]:
                continue
            bx1, by1, bx2, by2 = boxes[j]
            iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
            if iw <= 0 or ih <= 0:
                continue
            inter = iw * ih
            union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
            if union > 0 and inter / union > iou_thr:
                score += 0.5 * (w[cls[i]] + w[cls[j]]) * min(conf[i], conf[j]) * 2.0
    return score


def select_diverse(scored: list[tuple[float, str]], k: int, cap_log: int, cap_cam: int) -> list[str]:
    """Lấy k frame điểm cao nhất, mỗi log không quá cap_log, mỗi camera không quá cap_cam. Thiếu thì nới trần dần."""
    scored = sorted(scored, key=lambda x: (-x[0], x[1]))
    picked: list[str] = []
    taken: set[str] = set()
    n_log, n_cam = Counter(), Counter()
    while len(picked) < k:
        before = len(picked)
        for _, stem in scored:
            if len(picked) >= k:
                break
            if stem in taken:
                continue
            log, cam = parse_stem(stem)
            if n_log[log] >= cap_log or n_cam[cam] >= cap_cam:
                continue
            picked.append(stem)
            taken.add(stem)
            n_log[log] += 1
            n_cam[cam] += 1
        if len(picked) == before:
            if len(taken) >= len(scored):
                break
            cap_log, cap_cam = cap_log * 2, cap_cam * 2
    return picked


class Sim:
    def __init__(self, args) -> None:
        from ultralytics.utils import YAML

        self.a = args
        self.out: Path = args.out
        (self.out / "sets").mkdir(parents=True, exist_ok=True)
        d = YAML.load(args.data)
        root = Path(d.get("path") or Path(args.data).parent)
        self.img_train = root / d["train"]
        self.img_val = root / d["val"]
        self.lab_train = self.img_train.parent.parent / "labels" / self.img_train.name
        names = d["names"]
        self.names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
        self.ext = {}
        for p in self.img_train.iterdir():
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                self.ext[p.stem] = p.suffix
        self.pool = sorted(self.ext)
        cams = Counter(parse_stem(s)[1] for s in self.pool)
        if not args.step:
            status(self.out, f"pool: {len(self.pool)} frame train, camera: {dict(sorted(cams.items()))}")
        self.multi_cam = "?" not in cams  # dataset một camera (vd. KITTI): tên file không có camera / log, bỏ các trần đa dạng
        self.val_spec = self.img_val.as_posix()
        if args.val_limit:
            vs = sorted(p for p in self.img_val.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            random.Random(args.seed).shuffle(vs)
            vt = self.out / "sets" / "val_subset.txt"
            vt.write_text("\n".join(str(p) for p in sorted(vs[: args.val_limit])), encoding="utf-8")
            self.val_spec = vt.as_posix()

    # ---- file của từng vòng ----
    def tag(self, strat: str, r: int) -> str:
        return "r0" if r == 0 else f"{strat}-r{r}"

    def set_file(self, tag: str) -> Path:
        return self.out / "sets" / f"{tag}.txt"

    def write_set(self, tag: str, stems: list[str]) -> None:
        self.set_file(tag).write_text(
            "\n".join(str(self.img_train / f"{s}{self.ext[s]}") for s in sorted(stems)), encoding="utf-8"
        )

    def read_set(self, tag: str) -> list[str]:
        return [Path(ln).stem for ln in self.set_file(tag).read_text(encoding="utf-8").splitlines() if ln.strip()]

    def data_yaml(self, tag: str) -> Path:
        y = self.out / "sets" / f"{tag}.yaml"
        names = "\n".join(f"  {i}: {n}" for i, n in enumerate(self.names))
        y.write_text(f"train: {self.set_file(tag).as_posix()}\nval: {self.val_spec}\nnames:\n{names}\n", encoding="utf-8")
        return y

    # ---- train / chấm / chấm điểm pool ----
    def train(self, tag: str) -> Path:
        from finetune_yoloe import build
        from ultralytics.models.yolo.yoloe import YOLOEPETrainer

        a = self.a
        run = self.out / "runs" / tag
        last = run / "weights" / "last.pt"
        if (run / "DONE").exists() and last.exists():
            status(self.out, f"{tag}: train đã xong trước đó, bỏ qua")
            return last
        if run.exists():
            shutil.rmtree(run)  # lần trước bị ngắt giữa chừng: train lại vòng này
        n = len(self.read_set(tag))
        status(self.out, f"{tag}: train {n} frame x {a.epochs} epoch")
        t0 = time.time()
        model = build(a.weights)
        # cùng cấu hình với bước full của finetune_yoloe.py; không val mỗi epoch (chấm một lần ở cuối)
        model.train(data=str(self.data_yaml(tag)), imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device,
                    optimizer="AdamW", warmup_bias_lr=0.0, momentum=0.9, weight_decay=0.025, lr0=2e-4, lrf=0.1,
                    cos_lr=True, epochs=a.epochs, close_mosaic=min(2, a.epochs), val=False, seed=a.seed,
                    trainer=YOLOEPETrainer, project=str(self.out / "runs"), name=tag, exist_ok=True,
                    plots=False)  # fmt: skip
        if not last.exists():
            raise SystemExit(f"{tag}: train xong nhưng không thấy {last}")
        (run / "DONE").write_text(f"{time.time() - t0:.0f}", encoding="utf-8")
        status(self.out, f"{tag}: train xong sau {(time.time() - t0) / 60:.1f} phút")
        return last

    def evaluate(self, tag: str, weights: Path) -> dict:
        from ultralytics import YOLOE

        f = self.out / "metrics" / f"{tag}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        f.parent.mkdir(exist_ok=True)
        m = YOLOE(str(weights)).val(data=str(self.data_yaml(tag)), imgsz=self.a.imgsz, batch=8, device=self.a.device,
                                    task="detect", workers=self.a.workers, plots=False,
                                    project=str(self.out / "val_runs"), name=tag, exist_ok=True)  # fmt: skip
        b = m.box
        per = {self.names[int(c)]: {"ap50": round(float(b.ap50[i]), 4), "ap": round(float(b.ap[i]), 4),
                                    "p": round(float(b.p[i]), 4), "r": round(float(b.r[i]), 4)}
               for i, c in enumerate(b.ap_class_index)}  # fmt: skip
        res = {"mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4), "per_class": per}
        f.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        status(self.out, f"{tag}: val mAP50 {res['mAP50']}  mAP50-95 {res['mAP50_95']}")
        return res

    def score_pool(self, tag: str) -> None:
        """Chạy mô hình vòng trước trên các frame ứng viên (scores/<tag>.cands.json), ghi điểm ra scores/<tag>.json."""
        import torch
        from ultralytics import YOLOE

        d = self.out / "scores"
        job = json.loads((d / f"{tag}.cands.json").read_text(encoding="utf-8"))
        cands, w = job["cands"], job["weights"]
        model = YOLOE(job["model"])
        cuda = str(self.a.device) != "cpu"
        # nguồn phải là file .txt: đưa list đường dẫn thì Ultralytics nạp HẾT ảnh vào RAM và chạy thành một batch duy nhất
        src = d / f"{tag}.cands.txt"
        src.write_text("\n".join(str(self.img_train / f"{s}{self.ext[s]}") for s in cands), encoding="utf-8")
        res = model.predict(str(src), imgsz=self.a.imgsz, conf=0.05, batch=16, device=self.a.device, half=cuda,
                            verbose=False, stream=True)  # fmt: skip
        scored, t0 = {}, time.time()
        for n, r in enumerate(res, 1):
            s = Path(r.path).stem
            bx = r.boxes
            scored[s] = round(image_score(bx.xyxy.tolist(), [int(c) for c in bx.cls.tolist()], bx.conf.tolist(), w), 4)
            if n % 1000 == 0 or n == 100:
                rate = n / (time.time() - t0)
                mem = torch.cuda.memory_reserved() / 2**30 if cuda else 0
                print(f"  {n}/{len(cands)}  {rate:.1f} frame/s  VRAM {mem:.1f} GB", flush=True)
                if cuda and n >= 100 and rate < 3:
                    raise SystemExit(f"{tag}: chấm điểm quá chậm ({rate:.1f} frame/s), dừng để kiểm tra")
        if set(scored) != set(cands):
            raise SystemExit(f"{tag}: chấm được {len(scored)} / {len(cands)} frame")
        (d / f"{tag}.json").write_text(json.dumps(scored), encoding="utf-8")

    def sub(self, step: str, tag: str) -> None:
        """Mỗi bước train / chấm / chấm điểm chạy trong một tiến trình riêng: xong là trả hết VRAM cho bước sau."""
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--step", step, "--tag", tag])
        if r.returncode != 0:
            status(self.out, f"{tag}: bước {step} LỖI (mã {r.returncode})")
            raise SystemExit(1)

    # ---- vòng lặp chính ----
    def run(self) -> None:
        a = self.a
        rng = random.Random(a.seed)
        if not self.set_file("r0").exists():
            self.write_set("r0", rng.sample(self.pool, a.seed_size))
        summary = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "rounds": []}
        for strat in a.strategies:
            for r in range(a.rounds + 1):
                tag = self.tag(strat, r)
                if r > 0 and not self.set_file(tag).exists():
                    prev = self.tag(strat, r - 1)
                    labeled = self.read_set(prev)
                    lab = set(labeled)
                    unl = [s for s in self.pool if s not in lab]
                    sub = random.Random(f"{a.seed}-{strat}-{r}")
                    if strat == "random":
                        new = sub.sample(unl, a.add)
                    else:
                        prev_w = self.out / "runs" / prev / "weights" / "last.pt"
                        prev_m = json.loads((self.out / "metrics" / f"{prev}.json").read_text(encoding="utf-8"))
                        w = class_weights({k: v["ap50"] for k, v in prev_m["per_class"].items()}, self.names)
                        sf = self.out / "scores" / f"{tag}.json"
                        if not sf.exists():
                            sf.parent.mkdir(exist_ok=True)
                            cands = sub.sample(unl, min(a.candidates, len(unl)))
                            (self.out / "scores" / f"{tag}.cands.json").write_text(
                                json.dumps({"model": str(prev_w), "weights": w, "cands": cands}), encoding="utf-8"
                            )
                            status(self.out, f"{tag}: chấm điểm {len(cands)} frame chưa gán nhãn")
                            self.sub("score", tag)
                        scored = [(v, k) for k, v in json.loads(sf.read_text(encoding="utf-8")).items() if k not in lab]
                        new = select_diverse(scored, a.add, cap_log=max(3, math.ceil(a.add * 0.02)),
                                             cap_cam=math.ceil(a.add * 0.3) if self.multi_cam else a.add)  # fmt: skip
                        (self.out / "scores" / f"{tag}.weights.json").write_text(
                            json.dumps(dict(zip(self.names, [round(x, 3) for x in w])), indent=1), encoding="utf-8"
                        )
                    self.write_set(tag, labeled + new)
                stems = self.read_set(tag)
                if not (self.out / "metrics" / f"{tag}.json").exists():
                    self.sub("train", tag)
                    self.sub("eval", tag)
                met = json.loads((self.out / "metrics" / f"{tag}.json").read_text(encoding="utf-8"))
                prev_set = set(self.read_set(self.tag(strat, r - 1))) if r > 0 else set()
                added = [s for s in stems if s not in prev_set]
                if r == 0 and any(x["round"] == 0 for x in summary["rounds"]):
                    continue  # vòng 0 dùng chung, đã ghi ở chiến lược trước
                summary["rounds"].append({
                    "strategy": strat, "round": r, "tag": tag, "labeled": len(stems), **met,
                    "boxes_labeled": dict(zip(self.names, label_counts(self.lab_train, stems, len(self.names)))),
                    "added_cameras": dict(sorted(Counter(parse_stem(s)[1] for s in added).items())),
                    "added_logs": len({parse_stem(s)[0] for s in added}),
                })  # fmt: skip
                (self.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
                write_md(self.out, summary, self.names)
        status(self.out, "===== XONG =====")


def write_md(out: Path, summary: dict, names: list[str]) -> None:
    rows = summary["rounds"]
    r0 = next((x for x in rows if x["round"] == 0), None)
    weak = sorted(names, key=lambda n: r0["per_class"].get(n, {}).get("ap50", 0))[:4] if r0 else names[:4]
    md = ["# Mô phỏng active learning 2D: chọn nhắm lớp yếu so với chọn ngẫu nhiên", "",
          f"Lớp yếu (4 lớp có AP50 thấp nhất ở vòng 0): {', '.join(weak)}. Số trong ngoặc là số box của lớp đó trong tập đã gán nhãn.", "",
          "| Chiến lược | Vòng | Frame đã gán | mAP50 | mAP50-95 | " + " | ".join(f"AP50 {n}" for n in weak) + " | Camera của frame mới |",
          "|---|---|---|---|---|" + "---|" * len(weak) + "---|"]  # fmt: skip
    for x in rows:
        cells = [f"{x['per_class'].get(n, {}).get('ap50', 0):.3f} ({x['boxes_labeled'].get(n, 0)})" for n in weak]
        cams = ", ".join(f"{k.replace('CAM_', '')} {v}" for k, v in x["added_cameras"].items())
        md.append(f"| {x['strategy'] if x['round'] else 'chung'} | {x['round']} | {x['labeled']} | {x['mAP50']:.3f} | "
                  f"{x['mAP50_95']:.3f} | " + " | ".join(cells) + f" | {cams} |")  # fmt: skip
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="data.yaml của nuimages_to_yolo.py")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--weights", default="yoloe-26l-seg.pt")
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    ap.add_argument("--seed-size", type=int, default=2000)
    ap.add_argument("--add", type=int, default=2000, help="số frame gán thêm mỗi vòng")
    ap.add_argument("--rounds", type=int, default=3, help="số vòng chọn thêm sau vòng 0")
    ap.add_argument("--candidates", type=int, default=30000, help="số frame chưa gán nhãn được chấm điểm mỗi vòng")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4, help="cố định (không dùng -1) để mọi vòng train cùng điều kiện")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0, help="chỉ chấm trên N ảnh val (0 = toàn bộ)")
    ap.add_argument("--smoke", action="store_true", help="chạy thử: 64 + 32 frame, 1 vòng, 1 epoch")
    ap.add_argument("--step", choices=["train", "eval", "score"], default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tag", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.smoke:
        args.seed_size, args.add, args.rounds, args.candidates = 64, 32, 1, 128
        args.epochs, args.val_limit = 1, 64
    args.out = args.out.resolve()  # đường dẫn tuyệt đối: Ultralytics hiểu đường dẫn tương đối theo thư mục của data.yaml
    args.out.mkdir(parents=True, exist_ok=True)
    sim = Sim(args)
    if args.step == "train":
        sim.train(args.tag)
    elif args.step == "eval":
        sim.evaluate(args.tag, args.out / "runs" / args.tag / "weights" / "last.pt")
    elif args.step == "score":
        sim.score_pool(args.tag)
    else:
        sim.run()


if __name__ == "__main__":  # Windows: DataLoader nhiều tiến trình import lại file này
    main()
