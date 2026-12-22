"""Thử thêm các hướng domain adaptation cho detector 2D, so với mặc định g2 "Đa miền" (yoloe-26l-multidomain-1280.pt).

Một hàng đợi chạy tuần tự trên GPU: mỗi dòng của <out>/queue.txt là một lượt (tên, loại, tham số key=value). Lượt
xong ghi <out>/<tên>/DONE, lỗi ghi FAILED; chạy lại thì bỏ qua lượt đã xong (thêm dòng mới vào queue.txt trong lúc
chạy cũng được: hàng đợi đọc lại file sau mỗi lượt). Mỗi lượt xong cập nhật <out>/summary.md.

    python tools2d/da_more.py --final <HOME>/Desktop/Final --data-drive E: queue

Loại lượt:
    baseline  weights=<file .pt>                      chỉ chấm (g2, full...)
    train     seed= pseudo=global|perclass extra=a2,a3,a4 trainer=default|mt|dann
              (cùng công thức g2: train tiếp từ bản full 8 epoch, 1280 px, batch 4, AdamW 2e-4 cosine, STRONG_AUG;
              8.000 ảnh nuImages + nhãn giả KITTI / dashcam ngưỡng 0,5 của bản full)
    combine   như train nhưng tự chọn các hướng A1–A4 vượt nhiễu (A5)
    prep_a2 / prep_a3 / prep_a4                       chuẩn bị dữ liệu (frame + nhãn giả Drive, copy-paste, ngày -> đêm)
    tta       AdaBN / TENT trên g2 (A8)
    wait      file=<đường dẫn> text=<chuỗi>            chờ tới khi file có chuỗi (nhường GPU cho việc khác đang chạy)
    sam3label pick=<lượt prep_al> ckpt=<.pt> [fill=<.pt gốc>]  SAM 3.1 gán nhãn máy cho ảnh đã chọn -> <lượt>/sam3.json
    prep_al   strategy=al|rand budget= repeat= [model=<lượt train>] [exclude=<lượt prep,...>] [from=<lượt prep>]
              [pseudo=<lượt sam3label>] [fuse=union|agree]  vòng AL nhiều lượt; pseudo: nhãn máy (v2 ∪ SAM 3.1) thay
              nhãn thật; fuse=agree: box hai mô hình cùng thấy nhận ở ngưỡng thấp, box lẻ cần điểm cao

Bộ chấm (giống nhau cho mọi lượt): held-out nuScenes 4852 (tools2d/eval2d.py), KITTI val, nuImages val 2k, BDD val /
đêm / mưa (sets của generalize.py, AP50 tự tính), AP50 lớp motorcycle / bicycle / pedestrian, phan 1 nhãn tay (% bắt
được @0,30, số xe ngược chiều, box thừa). Phan 1 chỉ để chấm, không dùng để chọn gì.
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
import traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from generalize import BDD4_CLS, STRONG_AUG, evaluate  # noqa: E402
from self_train import NU_NAMES, finetune_trainer, iou, write_pseudo, write_yaml  # noqa: E402

RARE = [3, 4, 5, 6, 7]  # trailer, construction vehicle, pedestrian, bicycle, motorcycle
FOCUS = {"motorcycle": 7, "bicycle": 6, "pedestrian": 5}
SETS = ("kitti", "nuimg", "bdd")
DRIVE_KEEP = ("v00", "v02", "v03", "v04", "v07", "v13")  # video Drive dùng được (claude/xe-nguoc-chieu-loa-den, mục 7)


# ---------------------------------------------------------------- đường dẫn
class P:
    def __init__(self, a):
        self.final = Path(a.final)
        self.repo = Path(a.repo) if a.repo else HERE.parent
        self.out = Path(a.out) if a.out else self.final / "results" / "da_rag"
        self.gen = self.final / "results" / "generalize"
        self.phan1 = self.final / "results" / "vn_label_phan1"
        self.nusc = self.final / "nuscenes"
        self.teacher = Path(a.teacher) if a.teacher else self.final / "P-130" / "weights" / "yoloe-26l-nuimages-full-1280.pt"
        self.g2 = self.repo / "weights" / "yoloe-26l-multidomain-1280.pt"
        self.drive = a.data_drive.rstrip("\\/")
        self.nu_val = a.nu_val or self.remap("D:/Data/nuimages_yolo/images/val")
        self.videos = self.final / "drive_videos"
        self.phan1_video = self.final / "dashcam_vn" / "video da cat" / "Nguyen Van Cu - Mau Than - phan 1.mp4"

    def remap(self, p: str) -> str:
        """Ổ dữ liệu ngoài đổi chữ (D: -> E:): sửa đường dẫn đã ghi trong các file cũ (g2.txt, sets/*.json)."""
        s = str(p)
        for pre in ("D:\\Data", "D:/Data"):
            if s.startswith(pre):
                return self.drive + s[2:]
        return s


def status(out: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "da_more.status", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def jload(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jsave(p: Path, data) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def read_list(p: Path) -> list[str]:
    return [x.strip() for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]  # dấu cách trong tên


# ---------------------------------------------------------------- hàng đợi
def parse_queue(p: P) -> list[dict]:
    q = p.out / "queue.txt"
    runs = []
    for ln in read_list(q) if q.exists() else []:
        if ln.startswith("#"):
            continue
        parts = ln.split()
        r = {"name": parts[0], "kind": parts[1]}
        for kv in parts[2:]:
            k, _, v = kv.partition("=")
            r[k] = v
        runs.append(r)
    return runs


def run_dir(p: P, name: str) -> Path:
    return p.out / name


def cmd_queue(a, p: P) -> None:
    """Chạy lần lượt các lượt chưa xong; hết việc thì chờ dòng mới (tạo file STOP để thoát)."""
    status(p.out, "===== hàng đợi bắt đầu =====")
    idle = 0
    while not (p.out / "STOP").exists():
        todo = [r for r in parse_queue(p) if not (run_dir(p, r["name"]) / "DONE").exists()
                and not (run_dir(p, r["name"]) / "FAILED").exists()]  # fmt: skip
        if not todo:
            if idle == 0:
                status(p.out, "hết việc trong queue.txt, chờ dòng mới (tạo STOP để thoát)")
            idle += 1
            time.sleep(60)
            continue
        idle = 0
        r = todo[0]
        wait_for_worker(p, f"trước {r['name']}")
        d = run_dir(p, r["name"])
        d.mkdir(parents=True, exist_ok=True)
        status(p.out, f"--> {r['name']} ({r['kind']}) {r}")
        t0 = time.time()
        log = open(d / "run.log", "a", encoding="utf-8")
        rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *base_args(a), "run", r["name"]],
                            stdout=log, stderr=subprocess.STDOUT, check=False).returncode  # fmt: skip
        log.close()
        hours = (time.time() - t0) / 3600
        if rc == 0 and (d / "DONE").exists():
            status(p.out, f"<-- {r['name']} xong sau {hours:.2f} giờ")
        else:
            tail = (d / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            (d / "FAILED").write_text("\n".join(tail), encoding="utf-8")
            status(p.out, f"<-- {r['name']} LỖI (mã {rc}) sau {hours:.2f} giờ: {tail[-1] if tail else ''}")
        try:
            write_summary(p)
        except Exception:
            status(p.out, "ghi summary lỗi: " + traceback.format_exc().splitlines()[-1])
    status(p.out, "===== hàng đợi dừng (STOP) =====")


def base_args(a) -> list[str]:
    out = ["--final", str(a.final), "--data-drive", a.data_drive, "--device", a.device]
    for k in ("repo", "out", "teacher", "nu_val"):
        if getattr(a, k):
            out += [f"--{k.replace('_', '-')}", str(getattr(a, k))]
    if a.smoke:
        out.append("--smoke")
    return out


def sub(a, *args: str) -> None:
    """Bước nặng trong tiến trình riêng (giải phóng VRAM sau mỗi bước)."""
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), *base_args(a), *args], check=False)
    if r.returncode != 0:
        raise SystemExit(f"bước {' '.join(args)} lỗi (mã {r.returncode})")


def cmd_run(a, p: P, name: str) -> None:
    r = next((x for x in parse_queue(p) if x["name"] == name), None)
    if r is None:
        raise SystemExit(f"không có lượt {name} trong queue.txt")
    d = run_dir(p, name)
    jsave(d / "run.json", r)
    t0 = time.time()
    kind = r["kind"]
    if kind == "baseline":
        evaluate_run(a, p, name, Path(r.get("weights") or p.g2))
    elif kind in ("train", "combine"):
        if kind == "combine":
            r = resolve_combine(p, r)
            jsave(d / "run.json", r)
        w = train_run(a, p, name, r)
        evaluate_run(a, p, name, w)
    elif kind.startswith("prep_"):
        sub(a, kind, name)
    elif kind == "tta":
        sub(a, "tta", name)
    elif kind == "wait":
        f, text = Path(r["file"]), r.get("text", "")
        status(p.out, f"{name}: chờ {f} có '{text}'")
        while True:
            try:
                if f.exists() and text in f.read_text(encoding="utf-8", errors="replace"):
                    break
            except OSError:
                pass
            time.sleep(120)
        status(p.out, f"{name}: hết chờ")
    elif kind == "sam3label":
        wait_for_worker(p, name)
        src = run_dir(p, r["pick"]) / "picked.txt"
        tool = p.final / "s3_commit" / "tools2d" / "sam3_finetune" / "label_sam3.py"
        env = dict(os.environ, PYTHONPATH=f"{p.final / 'sam3ft'};{p.final / 'privacy_pkgs'}", HF_HUB_OFFLINE="1")
        cmd = [sys.executable, str(tool), "--list", str(src), "--ckpt", r["ckpt"], "--out", str(d / "sam3.json")]
        if r.get("fill"):
            cmd += ["--fill-from", r["fill"]]
        rc = subprocess.run(cmd, env=env, check=False).returncode
        if rc != 0:
            raise SystemExit(f"label_sam3 lỗi (mã {rc})")
    elif kind == "rag":
        rag = HERE / "rag_eval.py"
        wait_for_worker(p, name)
        rc = subprocess.run([sys.executable, str(rag), *base_args(a), "--name", name, *(f"--{k}={v}" for k, v in r.items()
                             if k not in ("name", "kind"))], check=False).returncode  # fmt: skip
        if rc != 0:
            raise SystemExit(f"rag_eval lỗi (mã {rc})")
    else:
        raise SystemExit(f"loại lượt lạ: {kind}")
    info = jload(d / "info.json") if (d / "info.json").exists() else {}
    info["run_hours"] = round((time.time() - t0) / 3600, 2)
    jsave(d / "info.json", info)
    (d / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")


# ---------------------------------------------------------------- dữ liệu train
def g2_lists(p: P) -> tuple[list[str], list[str]]:
    """(ảnh nuImages có nhãn thật, ảnh nhãn giả KITTI / dashcam) của g2, đường dẫn đã sửa ổ đĩa."""
    lines = [p.remap(x) for x in read_list(p.gen / "runs_cfg" / "g2.txt")]
    src = [x for x in lines if "nuimages_yolo" in x]
    return src, [x for x in lines if "nuimages_yolo" not in x]


def pseudo_perclass(p: P, d: Path, thr_common: float = 0.5, thr_rare: float = 0.3) -> tuple[list[str], dict]:
    """A1: nhãn giả của bản full trên ảnh đích (KITTI train + dashcam, như g2) với ngưỡng riêng: 0,5 cho lớp phổ biến,
    0,3 cho lớp hiếm (trailer, construction vehicle, pedestrian, bicycle, motorcycle)."""
    preds = jload(p.gen / "preds" / "full__tgt.json")
    targets = {k: Path(p.remap(v)) for k, v in jload(p.gen / "sets" / "tgt.json")["images"].items()}
    kept = {k: [b for b in v if b[4] >= (thr_rare if int(b[5]) in RARE else thr_common)] for k, v in preds.items()}
    imgs, cnt = write_pseudo(d, targets, kept)
    return imgs, {"pseudo_images": len(imgs), "pseudo_boxes": sum(cnt.values()), "thr": [thr_common, thr_rare],
                  "classes": {NU_NAMES[c]: n for c, n in sorted(cnt.items())}}  # fmt: skip


def resolve_combine(p: P, r: dict) -> dict:
    """A5: gộp các hướng A1–A4 có tác dụng. Tiêu chí (định trước, không dùng phan 1): trung bình AP50 của KITTI,
    nuImages, BDD hơn g2 nhiều hơn mức nhiễu (|g2-seed1 - g2| trên cùng trung bình), và held-out không tụt quá nhiễu."""
    rows = {x["name"]: x for x in load_rows(p)}
    g2, s1 = rows.get("g2"), rows.get("g2s1")
    if not g2 or not s1:
        raise SystemExit("A5 cần lượt g2 và g2s1 xong trước")

    def mean3(x):
        return sum(x[k] for k in ("kitti", "nuimg", "bdd")) / 3

    noise = abs(mean3(s1) - mean3(g2))
    noise_h = abs(s1.get("heldout", 0) - g2.get("heldout", 0))
    pick, why = {}, {}
    for name, key in (("A1", "pseudo"), ("A2", "a2"), ("A3", "a3"), ("A4", "a4")):
        x = rows.get(name)
        if not x:
            why[name] = "chưa có kết quả"
            continue
        gain = mean3(x) - mean3(g2)
        held = x.get("heldout", 0) - g2.get("heldout", 0)
        ok = gain > noise and held > -noise_h
        why[name] = f"Δtb3 {gain:+.4f} (nhiễu {noise:.4f}), Δheld-out {held:+.4f} -> {'chọn' if ok else 'bỏ'}"
        if ok:
            pick[name] = key
    out = dict(r)
    out["pseudo"] = "perclass" if "A1" in pick else "global"
    out["extra"] = ",".join(v for k, v in pick.items() if k != "A1")
    out["picked"] = ",".join(pick) or "none"
    out["why"] = why
    if not pick:
        out["skip"] = "1"
    return out


def train_run(a, p: P, name: str, r: dict) -> Path:
    d = run_dir(p, name)
    final_w = d / f"{name}.pt"
    if final_w.exists():
        return final_w
    if r.get("skip") == "1":
        raise SystemExit("A5: không hướng nào vượt nhiễu, không train (xem run.json/why)")
    src, pseudo = g2_lists(p)
    info = {"recipe": r}
    if r.get("pseudo") == "perclass":
        pseudo, info["pseudo"] = pseudo_perclass(p, d)
    extra = [e for e in r.get("extra", "").split(",") if e]
    lists = {"nuimages": src, "pseudo": pseudo}
    for e in extra:
        f = p.out / f"prep_{e}" / "list.txt"
        if not f.exists():
            raise SystemExit(f"thiếu dữ liệu {e}: chạy lượt prep_{e} trước")
        lists[e] = read_list(f)
    if a.smoke:
        lists = {k: v[:12] for k, v in lists.items()}
    train = [x for v in lists.values() for x in v]
    info["n_images"] = {k: len(v) for k, v in lists.items()}
    if r.get("trainer") in ("mt", "dann"):
        tgt = list(pseudo) + [x for e in extra if e == "a2" for x in lists[e]]  # ảnh miền đích (không nhãn thật)
        (d / "target.txt").write_text("\n".join(tgt), encoding="utf-8")
        info["n_target"] = len(tgt)
    (d / "train.txt").write_text("\n".join(train), encoding="utf-8")
    val = p.out / "nuimg_val2k.txt"  # Ultralytics vẫn chấm val ở epoch cuối: dùng 2k ảnh của bộ chấm cho nhanh
    if not val.exists() and not a.smoke:
        val.write_text("\n".join(set_images(p, "nuimg", False).values()), encoding="utf-8")
    write_yaml(d / "data.yaml", (d / "train.txt").as_posix(), val.as_posix() if val.exists() else p.nu_val)
    jsave(d / "info.json", info)
    status(p.out, f"{name}: train {len(train)} ảnh {info['n_images']} seed {r.get('seed', 0)} trainer {r.get('trainer', 'default')}")
    sub(a, "train", name)
    info = jload(d / "info.json")
    info["train_min"] = float((d / "runs" / "w" / "TRAIN_MIN").read_text())
    jsave(d / "info.json", info)
    shutil.copyfile(d / "runs" / "w" / "weights" / "last.pt", final_w)
    status(p.out, f"{name}: train xong sau {info['train_min']} phút")
    return final_w


def wait_for_worker(p: P, where: str) -> float:
    """Worker web (src.worker, cùng GPU) đang làm việc của người dùng thì nhường GPU: xả bộ nhớ đệm CUDA rồi đợi nó xong.
    Tín hiệu: worker_data/_busy (worker ghi khi nhận việc, xoá khi xong; bỏ qua file cũ hơn 3 giờ). Trả về số giây đã đợi."""
    f = p.final / "worker_data" / "_busy"
    t0, told = time.time(), False
    while not (p.out / "NO_YIELD").exists():
        try:
            if time.time() - f.stat().st_mtime > 3 * 3600:
                break
        except OSError:  # không có file: worker rảnh
            break
        if not told:
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
            status(p.out, f"{where}: worker web đang chạy việc của người dùng, tạm dừng để nhường GPU")
            told = True
        time.sleep(5)
    waited = time.time() - t0
    if told:
        status(p.out, f"{where}: chạy tiếp sau {waited:.0f} s nhường GPU")
    return waited if told else 0.0


def step_train(a, p: P, name: str) -> None:
    from ultralytics import YOLOE

    d = run_dir(p, name)
    r = jload(d / "run.json")
    kind = r.get("trainer", "default")
    if kind == "default":
        trainer = finetune_trainer()
    else:
        from da_trainers import dann_trainer, mean_teacher_trainer

        tgt = read_list(d / "target.txt")
        trainer = mean_teacher_trainer(tgt, d, conf=0.5, imgsz=640 if a.smoke else 1280) if kind == "mt" \
            else dann_trainer(lambda f: "nuimages_yolo" not in f.replace("\\", "/"), lam=float(r.get("lam", 0.1)))  # fmt: skip
    t0 = time.time()
    paused = [0.0]
    imgsz, batch, epochs, workers = (320, 2, 1, 0) if a.smoke else (1280, 4, int(r.get("epochs", 8)), 8)
    model = YOLOE(str(p.teacher))
    model.add_callback("on_train_batch_start", lambda _tr: paused.__setitem__(0, paused[0] + wait_for_worker(p, name)))
    model.train(
        data=str(d / "data.yaml"), imgsz=imgsz, batch=batch, workers=workers, device=a.device, optimizer="AdamW",
        warmup_bias_lr=0.0, momentum=0.9, weight_decay=0.025, lr0=2e-4, lrf=0.1, cos_lr=True, epochs=epochs,
        close_mosaic=min(2, epochs), val=False, seed=int(r.get("seed", 0)), trainer=trainer, project=str(d / "runs"),
        name="w", exist_ok=True, plots=False, amp=a.device != "cpu", **STRONG_AUG)  # fmt: skip
    (d / "runs" / "w" / "TRAIN_MIN").write_text(f"{(time.time() - t0 - paused[0]) / 60:.1f}", encoding="utf-8")  # không tính lúc nhường GPU


# ---------------------------------------------------------------- chấm
def set_images(p: P, s: str, smoke: bool) -> dict:
    d = jload(p.gen / "sets" / f"{s}.json")
    imgs = {k: p.remap(v) for k, v in d["images"].items()}
    if smoke:
        imgs = dict(list(imgs.items())[:16])
    return imgs


def phan1_images(p: P) -> dict:
    return {f.stem: str(f) for f in sorted((p.phan1 / "kf").glob("*.jpg"))}


def step_predict(a, p: P, name: str, set_name: str, weights: str) -> None:
    from ultralytics import YOLOE

    d = run_dir(p, name) / "preds"
    d.mkdir(parents=True, exist_ok=True)
    images = phan1_images(p) if set_name == "phan1" else set_images(p, set_name, a.smoke)
    src = d / f"{set_name}.txt"
    src.write_text("\n".join(images.values()), encoding="utf-8")
    if Path(weights).name == "yoloe-26l-seg.pt":  # v0: YOLOE gốc chưa fine-tune, hỏi bằng tên 10 lớp (như generalize zeroshot)
        from finetune_yoloe import build

        model = build(weights)
        model.set_classes(NU_NAMES, model.get_text_pe(NU_NAMES))
    else:
        model = YOLOE(weights)
    out = {}
    t0 = time.time()
    for r in model.predict(str(src), imgsz=1280, conf=0.01, batch=16, device=a.device, half=a.device != "cpu",
                           verbose=False, stream=True):  # fmt: skip
        wait_for_worker(p, f"{name}: dự đoán {set_name}")
        b = r.boxes
        xy = b.xyxy if set_name == "phan1" else b.xyxyn  # phan 1: pixel (nhãn tay ghi pixel)
        out[Path(r.path).stem] = [[*[round(v, 5) for v in q], round(s, 4), int(c)]
                                  for q, s, c in zip(xy.tolist(), b.conf.tolist(), b.cls.tolist())]  # fmt: skip
    if set(out) != set(images):
        raise SystemExit(f"{name} / {set_name}: dự đoán được {len(out)} / {len(images)} ảnh")
    jsave(d / f"{set_name}.json", out)
    (d / f"{set_name}.sec").write_text(f"{time.time() - t0:.1f}", encoding="utf-8")
    src.unlink()


def phan1_score(p: P, pred_all: dict, th: float = 0.30, keys: list[str] | None = None) -> dict:
    """Như glare_g4.phan1_table: bắt được = IoU >= 0,5 và đúng lớp; box thừa = không trùng nhãn nào (IoU < 0,5) và
    không nằm trong vùng bỏ qua."""
    labels = jload(p.phan1 / "labels_phan1.json")
    oncoming = jload(p.phan1 / "onc_phan1.json")
    n_all = n_onc = ok_all = ok_onc = fp = 0
    for k, boxes in labels.items():
        if keys is not None and k not in keys:
            continue
        gts = [g for g in boxes if g[4] != "ignore"]
        ign = [g for g in boxes if g[4] == "ignore"]
        preds = [[*b[:4], NU_NAMES[int(b[5])], b[4]] for b in pred_all.get(f"{int(k):05d}", [])
                 if b[4] >= th and NU_NAMES[int(b[5])] not in ("barrier", "traffic cone")]  # fmt: skip
        for g in gts:
            onc = any(iou(g, o) > 0.9 for o in oncoming.get(k, []))
            hit = any(iou(b, g) >= 0.5 and b[4] == g[4] for b in preds)
            n_all += 1
            ok_all += hit
            n_onc += onc
            ok_onc += hit and onc
        fp += sum(1 for b in preds if not any(iou(b, g) >= 0.5 for g in gts) and not any(iou(b, g) > 0.3 for g in ign))
    return {"recall": ok_all / max(1, n_all), "onc": ok_onc, "n_onc": n_onc, "n_all": n_all, "fp": fp}


def score_preds(p: P, preds: dict[str, dict], smoke: bool = False) -> dict:
    """Một dòng của bảng tổng từ dự đoán các tập."""
    row = {}
    for s in SETS:
        if s not in preds:
            continue
        d = jload(p.gen / "sets" / f"{s}.json")
        labels = d["labels"]
        if smoke:
            labels = {k: labels[k] for k in list(preds[s])}
        e = evaluate(preds[s], labels, d["classes"])
        row[s] = e["mAP50"]
        for cname in FOCUS:
            if cname in e["per_class"] and s in ("nuimg", "bdd"):
                row[f"{s}_{cname}"] = e["per_class"][cname]["ap50"]
        if s == "bdd":
            at = d["attrs"]
            row["bdd4"] = evaluate(preds[s], labels, BDD4_CLS)["mAP50"]
            for nm, key, val in (("bdd_night", "timeofday", "night"), ("bdd_rain", "weather", "rainy")):
                st = [k for k in labels if at[k][key] == val]
                if st:
                    row[nm] = evaluate(preds[s], labels, d["classes"], st)["mAP50"]
    if "phan1" in preds:
        ph = phan1_score(p, preds["phan1"])
        row.update(phan1=ph["recall"], phan1_onc=ph["onc"], phan1_fp=ph["fp"])
        ph10 = phan1_score(p, preds["phan1"], 0.10)
        row.update(phan1_10=ph10["recall"], phan1_onc_10=ph10["onc"])
    return row


def evaluate_run(a, p: P, name: str, weights: Path) -> dict:
    d = run_dir(p, name)
    preds = {}
    for s in (*SETS, "phan1"):
        f = d / "preds" / f"{s}.json"
        if not f.exists():
            t0 = time.time()
            sub(a, "predict", name, s, str(weights))
            status(p.out, f"{name}: dự đoán {s} {time.time() - t0:.0f} s")
        preds[s] = jload(f)
    row = score_preds(p, preds, a.smoke)
    held = d / "det2d.json"
    if not held.exists() and not a.smoke:
        wait_for_worker(p, f"{name}: held-out")
        cache = d / "cache_eval2d"
        rc = subprocess.run([sys.executable, str(HERE / "eval2d.py"), "--dataroot", str(p.nusc), "--weights", str(weights),
                             "--splits", "heldout", "--cache", str(cache), "--out", str(held)],
                            cwd=str(p.repo), check=False).returncode  # fmt: skip
        shutil.rmtree(cache, ignore_errors=True)
        if rc != 0:
            status(p.out, f"{name}: held-out nuScenes lỗi (mã {rc})")
    if held.exists():
        r = next(iter(v for k, v in jload(held).items() if k.endswith(":heldout")), None)
        if r:
            row["heldout"] = r["mAP50"]
            for cname in FOCUS:
                row[f"held_{cname}"] = r["ap"].get(cname)
    info = jload(d / "info.json") if (d / "info.json").exists() else {}
    row.update(name=name, train_min=info.get("train_min"))
    jsave(d / "row.json", row)
    status(p.out, f"{name}: " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    return row


# ---------------------------------------------------------------- bảng tổng
COLS = [("heldout", "Held-out nuSc"), ("kitti", "KITTI"), ("nuimg", "nuImg 2k"), ("bdd", "BDD"),
        ("bdd_night", "BDD đêm"), ("bdd_rain", "BDD mưa"), ("nuimg_motorcycle", "nuImg moto"),
        ("nuimg_bicycle", "nuImg xe đạp"), ("nuimg_pedestrian", "nuImg người"), ("bdd_motorcycle", "BDD moto"),
        ("bdd_bicycle", "BDD xe đạp"), ("bdd_pedestrian", "BDD người"), ("phan1", "phan1 @0,30"),
        ("phan1_onc", "ngược chiều /22"), ("phan1_fp", "box thừa"), ("train_min", "phút train")]  # fmt: skip


def load_rows(p: P) -> list[dict]:
    rows = []
    for r in parse_queue(p):
        f = run_dir(p, r["name"]) / "row.json"
        if f.exists():
            rows.append(jload(f))
        for extra in sorted(run_dir(p, r["name"]).glob("row_*.json")):  # lượt tta: nhiều dòng
            rows.append(jload(extra))
    return rows


def write_summary(p: P) -> None:
    rows = load_rows(p)
    md = ["# Domain adaptation + RAG cho detector 2D (so với g2 Đa miền)", "",
          f"Cập nhật {time.strftime('%Y-%m-%d %H:%M')}. AP50; phan 1: % xe bắt được @0,30 (IoU ≥ 0,5, đúng lớp), số xe "
          "ngược chiều loá bắt được /22, box thừa. Nhiễu = |g2-seed1 − g2|.", ""]  # fmt: skip
    g2 = next((r for r in rows if r["name"] == "g2"), None)
    s1 = next((r for r in rows if r["name"] == "g2s1"), None)
    cols = [(k, h) for k, h in COLS if any(k in r for r in rows)]
    md += ["| Lượt | " + " | ".join(h for _, h in cols) + " |", "|---|" + "---|" * len(cols)]

    def fmt(k, v):
        if v is None:
            return "—"
        if k in ("phan1_onc", "phan1_fp"):
            return str(v)
        if k == "train_min":
            return f"{v:.0f}"
        if k == "phan1":
            return f"{v:.1%}"
        return f"{v:.3f}"

    for r in rows:
        cells = []
        for k, _ in cols:
            v = r.get(k)
            cell = fmt(k, v)
            if g2 and s1 and r["name"] not in ("g2", "g2s1") and isinstance(v, float) and k in g2 and k in s1 \
                    and k not in ("train_min",):  # fmt: skip
                noise = abs(s1[k] - g2[k])
                dv = v - g2[k]
                if abs(dv) > noise and abs(dv) > 1e-9:
                    cell += " ▲" if dv > 0 else " ▼"
            cells.append(cell)
        md.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    md += ["", "▲ / ▼: hơn / kém g2 nhiều hơn mức nhiễu của chính cột đó.", ""]
    for r in parse_queue(p):
        d = run_dir(p, r["name"])
        st = "xong" if (d / "DONE").exists() else "LỖI" if (d / "FAILED").exists() else "chờ / đang chạy"
        info = jload(d / "info.json") if (d / "info.json").exists() else {}
        md.append(f"- **{r['name']}** ({r['kind']}): {st}" + (f", {info['run_hours']} giờ" if "run_hours" in info else "")
                  + (f" — {info['note']}" if info.get("note") else ""))  # fmt: skip
    rag = sorted(p.out.glob("*/rag_summary.md"))
    for f in rag:
        md += ["", f.read_text(encoding="utf-8")]
    (p.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    jsave(p.out / "summary.json", rows)


# ---------------------------------------------------------------- A2: thêm miền nhãn giả (video Drive)
def extract(video: Path, dst: Path, fps: float = 2.0) -> list[Path]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / fps))
    dst.mkdir(parents=True, exist_ok=True)
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            if frame.shape[0] > frame.shape[1]:  # quay dọc: bỏ
                break
            f = dst / f"{video.stem[:3]}__{i:06d}.jpg"
            cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(f))
            out.append(f)
        i += 1
    cap.release()
    return out


def prep_a2(a, p: P, name: str) -> None:
    d = run_dir(p, name)
    vids = sorted(v for v in p.videos.glob("*.mp4") if v.stem[:3] in DRIVE_KEEP)
    if len(vids) != len(DRIVE_KEEP) and not a.smoke:
        raise SystemExit(f"cần đủ 6 video Drive trong {p.videos}, đang có {[v.name for v in vids]}")
    frames = []
    for v in vids:
        frames += extract(v, d / "frames", 2.0)[: 8 if a.smoke else None]
    status(p.out, f"{name}: {len(frames)} frame từ {len(vids)} video Drive")
    from ultralytics import YOLOE

    lst = d / "frames.txt"
    lst.write_text("\n".join(map(str, frames)), encoding="utf-8")
    model = YOLOE(str(p.teacher))  # cùng thầy với g2 (bản full)
    preds = {}
    for r in model.predict(str(lst), imgsz=1280, conf=0.05, batch=16, device=a.device, half=a.device != "cpu",
                           verbose=False, stream=True):  # fmt: skip
        wait_for_worker(p, name)
        b = r.boxes
        preds[Path(r.path).stem] = [[*[round(v, 5) for v in xy], round(s, 4), int(c)]
                                    for xy, s, c in zip(b.xyxyn.tolist(), b.conf.tolist(), b.cls.tolist())]  # fmt: skip
    kept = {k: [b for b in v if b[4] >= 0.5] for k, v in preds.items()}
    imgs, cnt = write_pseudo(d, {f.stem: f for f in frames}, kept)
    (d / "list.txt").write_text("\n".join(imgs), encoding="utf-8")
    jsave(d / "info.json", {"frames": len(frames), "pseudo_images": len(imgs), "pseudo_boxes": sum(cnt.values()),
                            "videos": [v.name for v in vids], "classes": {NU_NAMES[c]: n for c, n in sorted(cnt.items())}})  # fmt: skip
    status(p.out, f"{name}: {len(imgs)} ảnh nhãn giả, {sum(cnt.values())} box")


# ---------------------------------------------------------------- L: nhãn thật miền đích chọn bằng active learning
AL_W = {"motorcycle": 1.0, "bicycle": 1.0, "pedestrian": 0.6, "bus": 0.5, "truck": 0.5, "trailer": 0.5,
        "construction vehicle": 0.5, "car": 0.15}  # fmt: skip


def prep_al(a, p: P, name: str) -> None:
    """Chọn `budget` ảnh BDD train ban đêm (nhãn thật của BDD = người gán nhãn mô phỏng) để thêm vào công thức g2.
    strategy=rand: ngẫu nhiên (seed 0). strategy=al: g2 dự đoán cả kho, điểm ảnh = tổng trên các box (conf >= 0,1) của
    trọng số lớp (lớp yếu trên BDD: xe máy, xe đạp, người) x độ bất định 1 - |2·conf - 1|; lấy ảnh điểm cao nhất.
    list.txt lặp mỗi ảnh `repeat` lần (300 ảnh giữa ~15.000 ảnh của g2 mới đủ trọng lượng)."""
    d = run_dir(p, name)
    r = jload(d / "run.json")
    budget, strategy, repeat = int(r.get("budget", 300)), r.get("strategy", "al"), int(r.get("repeat", 3))
    pool = [p.remap(x) for x in read_list(Path(p.drive + "/Data/bdd_night") / "train.txt")]
    pool = [x for x in pool if Path(yolo_label(x)).exists()]
    excl = {x for e in r.get("exclude", "").split(",") if e for x in read_list(run_dir(p, e) / "picked.txt")}
    pool = [x for x in pool if x not in excl]
    if a.smoke:
        pool, budget = pool[:24], min(budget, 6)
    model_w = str(run_dir(p, r["model"]) / f"{r['model']}.pt") if r.get("model") else str(p.g2)
    info = {"pool": len(pool), "excluded": len(excl), "budget": budget, "strategy": strategy, "repeat": repeat,
            "model": model_w}  # fmt: skip
    if r.get("from"):
        pick = read_list(run_dir(p, r["from"]) / "picked.txt")
        info["strategy"] = f"giống {r['from']}"
    elif strategy == "rand":
        pick = random.Random(int(r.get("seed", 0)) + len(excl)).sample(pool, min(budget, len(pool)))
    else:
        from ultralytics import YOLOE

        cache = d / "pool_preds.json"
        preds = jload(cache) if cache.exists() else {}
        todo = [x for x in pool if Path(x).stem not in preds]
        if todo:
            lst = d / "pool.txt"
            lst.write_text("\n".join(todo), encoding="utf-8")
            for res in YOLOE(model_w).predict(str(lst), imgsz=1280, conf=0.1, batch=16, device=a.device,
                                                 half=a.device != "cpu", verbose=False, stream=True):  # fmt: skip
                wait_for_worker(p, name)
                preds[Path(res.path).stem] = [[round(float(s), 4), int(c)] for s, c in zip(res.boxes.conf.tolist(), res.boxes.cls.tolist())]
            jsave(cache, preds)
        score = {x: sum(AL_W.get(NU_NAMES[c], 0.3) * (1 - abs(2 * s - 1)) for s, c in preds.get(Path(x).stem, [])) for x in pool}
        pick = sorted(pool, key=lambda x: -score[x])[:budget]
        info["score_mean_pick"] = round(sum(score[x] for x in pick) / max(1, len(pick)), 3)
        info["score_mean_pool"] = round(sum(score.values()) / max(1, len(score)), 3)
    cnt = Counter()
    for x in pick:
        cnt.update(NU_NAMES[int(row[0])] for row in yolo_rows(x))
    info["boxes"] = dict(cnt.most_common())
    (d / "picked.txt").write_text("\n".join(pick), encoding="utf-8")
    train_imgs = pick
    if r.get("pseudo"):  # nhãn máy thay người gán: v2 (điểm >= thr_v2) ∪ SAM 3.1 (>= thr_sam, không trùng box v2 cùng lớp)
        train_imgs, info["pseudo"] = machine_labels(a, p, d, pick, r)
    (d / "list.txt").write_text("\n".join(x for x in train_imgs for _ in range(repeat)), encoding="utf-8")
    jsave(d / "info.json", info)
    status(p.out, f"{name}: {len(pick)} ảnh ({strategy}) từ kho {len(pool)}, box {dict(cnt.most_common())}")


def agree_fuse(v2: list, sam: list, lo_v2: float, lo_sam: float, hi_v2: float, hi_sam: float, thr: float = 0.55) -> list:
    """Ghép nhãn máy theo mức đồng thuận: cặp box v2 / SAM cùng lớp IoU >= thr (ghép tham lam theo điểm) nhận khi cả hai
    qua ngưỡng thấp, toạ độ trung bình có trọng số điểm, điểm = max; box lẻ chỉ nhận khi qua ngưỡng cao của mô hình đó."""
    a = sorted((b for b in v2 if b[4] >= lo_v2), key=lambda b: -b[4])
    s = sorted((q for q in sam if q[4] >= lo_sam), key=lambda q: -q[4])
    used, out = [False] * len(s), []
    for b in a:
        cand = [(iou(b, q), j) for j, q in enumerate(s) if not used[j] and int(q[5]) == int(b[5])]
        best = max(cand, default=(0.0, -1))
        if best[0] >= thr:
            q = s[best[1]]
            used[best[1]] = True
            w1, w2 = b[4], q[4]
            out.append([(b[k] * w1 + q[k] * w2) / (w1 + w2) for k in range(4)] + [max(w1, w2), int(b[5])])
        elif b[4] >= hi_v2:
            out.append(list(b[:6]))
    out += [list(q[:6]) for j, q in enumerate(s) if not used[j] and q[4] >= hi_sam]
    return out


def machine_labels(a, p: P, d: Path, pick: list[str], r: dict) -> tuple[list[str], dict]:
    """Nhãn máy cho ảnh đã chọn, đo so với nhãn thật của BDD (P / R ở IoU 0,5) để biết "người gán nhãn máy" tốt cỡ nào."""
    from ultralytics import YOLOE

    thr_v2, thr_sam = float(r.get("thr_v2", 0.5)), float(r.get("thr_sam", 0.55))
    fuse = r.get("fuse", "union")
    # fuse=agree: box hai mô hình cùng thấy (cùng lớp, IoU >= 0,55) nhận ở ngưỡng thấp (v2 >= lo_v2, SAM >= lo_sam), toạ độ
    # trung bình theo điểm (WBF); box chỉ một bên thấy cần điểm cao (v2 >= thr_v2, SAM >= hi_sam)
    lo_v2, lo_sam, hi_sam = float(r.get("lo_v2", 0.25)), float(r.get("lo_sam", 0.3)), float(r.get("hi_sam", 0.7))
    sam = jload(run_dir(p, r["pseudo"]) / "sam3.json")
    v2 = {}
    lst = d / "pick.txt"
    lst.write_text("\n".join(pick), encoding="utf-8")
    conf_v2 = min(thr_v2, lo_v2) if fuse == "agree" else thr_v2
    for res in YOLOE(str(p.g2)).predict(str(lst), imgsz=1280, conf=conf_v2, batch=16, device=a.device,
                                        half=a.device != "cpu", verbose=False, stream=True):  # fmt: skip
        b = res.boxes
        v2[Path(res.path).stem] = [[*q, s, int(c)] for q, s, c in zip(b.xyxyn.tolist(), b.conf.tolist(), b.cls.tolist())]
    kept, tp, n_pred, n_gt = {}, 0, 0, 0
    for x in pick:
        st = Path(x).stem
        if fuse == "agree":
            boxes = agree_fuse(v2.get(st, []), sam.get(st, []), lo_v2, lo_sam, thr_v2, hi_sam)
        else:
            boxes = list(v2.get(st, []))
            for q in sam.get(st, []):
                if q[4] >= thr_sam and not any(int(b[5]) == int(q[5]) and iou(b, q) >= 0.55 for b in boxes):
                    boxes.append(q)
        kept[st] = boxes
        gt = [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, c] for c, cx, cy, w, h in yolo_rows(x)]
        used = [False] * len(gt)
        for b in sorted(boxes, key=lambda b: -b[4]):
            cand = [(iou(b, g), i) for i, g in enumerate(gt) if not used[i] and int(g[4]) == int(b[5])]
            best = max(cand, default=(0.0, -1))
            if best[0] >= 0.5:
                used[best[1]], tp = True, tp + 1
        n_pred, n_gt = n_pred + len(boxes), n_gt + len(gt)
    imgs, cnt = write_pseudo(d, {Path(x).stem: Path(x) for x in pick}, kept)
    return imgs, {"fuse": fuse, "thr_v2": thr_v2, "thr_sam": thr_sam, "lo_v2": lo_v2, "lo_sam": lo_sam, "hi_sam": hi_sam, "boxes": sum(cnt.values()), "gt_boxes": n_gt,
                  "precision_vs_gt": round(tp / max(n_pred, 1), 3), "recall_vs_gt": round(tp / max(n_gt, 1), 3),
                  "classes": {NU_NAMES[c]: n for c, n in sorted(cnt.items())}}  # fmt: skip


def yolo_label(img: str) -> str:
    lab = img.replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")
    return str(Path(lab).with_suffix(".txt"))


# ---------------------------------------------------------------- A3: copy-paste lớp hiếm
def yolo_rows(img: str) -> list[list[float]]:
    lab = img.replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")
    lab = str(Path(lab).with_suffix(".txt"))
    out = []
    if Path(lab).exists():
        for ln in Path(lab).read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if len(v) >= 5:
                out.append([int(v[0]), *map(float, v[1:5])])
    return out


def prep_a3(a, p: P, name: str) -> None:
    """Cắt xe máy / xe đạp / người bằng mask SAM 2.1 (prompt = box nhãn) từ nhãn thật nuImages và nhãn giả dashcam VN,
    dán sát ống kính (to, chạm đáy ảnh), sát mép trái / phải; bỏ nhãn cũ bị che > 60%."""
    import cv2
    import numpy as np
    from ultralytics import SAM

    d = run_dir(p, name)
    rng = random.Random(0)
    src, pseudo = g2_lists(p)
    n_inst, n_img = (24, 12) if a.smoke else (1500, 3000)
    cand = []
    for img in rng.sample(src, min(len(src), 4000)) + [x for x in pseudo if "__" in Path(x).stem]:
        for c, cx, cy, w, h in yolo_rows(img):
            if c in (5, 6, 7) and h >= 0.12 and w >= 0.03 and 0.02 < cx - w / 2 and cx + w / 2 < 0.98:
                cand.append((img, c, cx, cy, w, h))
    rng.shuffle(cand)
    by_cls = {c: [x for x in cand if x[1] == c] for c in (5, 6, 7)}
    share = {7: 0.45, 6: 0.25, 5: 0.30}
    pick = [x for c in by_cls for x in by_cls[c][: int(n_inst * share[c])]]
    status(p.out, f"{name}: ứng viên {len(cand)} ({ {NU_NAMES[c]: len(v) for c, v in by_cls.items()} }), lấy {len(pick)}")
    sam = SAM("sam2.1_b.pt")
    inst_dir = d / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    insts = []
    by_img: dict[str, list] = {}
    for x in pick:
        by_img.setdefault(x[0], []).append(x)
    for k, (img_path, items) in enumerate(by_img.items()):
        img = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]
        boxes = [[(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H] for _, _, cx, cy, w, h in items]
        wait_for_worker(p, name)
        res = sam(img, bboxes=boxes, device=a.device, verbose=False)[0]
        if res.masks is None:
            continue
        for (_, c, *_), bx, m in zip(items, boxes, res.masks.data.cpu().numpy(), strict=False):
            x1, y1, x2, y2 = (int(round(v)) for v in bx)
            mk = (m[y1:y2, x1:x2] > 0.5).astype(np.uint8) * 255
            if mk.size == 0 or mk.mean() < 255 * 0.25:  # mask quá nhỏ trong box: SAM hụt
                continue
            rgba = np.dstack([img[y1:y2, x1:x2], mk])
            f = inst_dir / f"{len(insts):05d}_{NU_NAMES[c]}.png"
            cv2.imencode(".png", rgba)[1].tofile(str(f))
            insts.append((str(f), c))
        if k % 200 == 0:
            status(p.out, f"{name}: mask {len(insts)} vật ({k}/{len(by_img)} ảnh)")
    del sam
    bases = rng.sample(src, min(len(src), n_img // 2)) + rng.sample(pseudo, min(len(pseudo), n_img - n_img // 2))
    di, dl = d / "images" / "train", d / "labels" / "train"
    di.mkdir(parents=True, exist_ok=True)
    dl.mkdir(parents=True, exist_ok=True)
    out, cnt = [], Counter()
    nrng = np.random.default_rng(0)
    for j, b in enumerate(bases):
        img = cv2.imdecode(np.fromfile(b, np.uint8), cv2.IMREAD_COLOR)
        if img is None or not insts:
            continue
        H, W = img.shape[:2]
        rows = yolo_rows(b)
        cover = np.zeros((H, W), np.uint8)
        new = []
        for _ in range(rng.randint(1, 2)):
            f, c = insts[rng.randrange(len(insts))]
            rgba = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED)
            hh = int(H * rng.uniform(0.35, 0.8))  # sát ống kính: cao 35-80% ảnh
            ww = max(4, int(rgba.shape[1] * hh / rgba.shape[0]))
            if ww > W * 0.6:
                continue
            rgba = cv2.resize(rgba, (ww, hh), interpolation=cv2.INTER_LINEAR)
            if rng.random() < 0.5:
                rgba = rgba[:, ::-1]
            side = rng.random()
            x0 = rng.randint(-ww // 3, int(W * 0.15)) if side < 0.4 else (
                rng.randint(int(W * 0.85) - ww, W - 2 * ww // 3) if side < 0.8 else rng.randint(0, W - ww))  # fmt: skip
            y1 = H + rng.randint(-int(H * 0.08), int(hh * 0.25))  # đáy chạm / tràn khỏi đáy ảnh
            y0 = y1 - hh
            xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y1)
            if xb - xa < 8 or yb - ya < 8:
                continue
            patch = rgba[ya - y0 : yb - y0, xa - x0 : xb - x0]
            alpha = cv2.GaussianBlur(patch[..., 3].astype(np.float32) / 255, (5, 5), 0)[..., None]
            region = img[ya:yb, xa:xb].astype(np.float32)
            rgb = patch[..., :3].astype(np.float32)
            gain = np.clip((region.mean() + 1) / (rgb[alpha[..., 0] > 0.5].mean() + 1), 0.4, 1.6) if (alpha > 0.5).any() else 1
            rgb = np.clip(rgb * (0.5 + 0.5 * gain) + nrng.normal(0, 2, rgb.shape), 0, 255)
            img[ya:yb, xa:xb] = (region * (1 - alpha) + rgb * alpha).astype(np.uint8)
            m = (alpha[..., 0] > 0.5).astype(np.uint8)
            cover[ya:yb, xa:xb] |= m
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            new.append([c, (xa + xs.min() + xa + xs.max() + 1) / 2 / W, (ya + ys.min() + ya + ys.max() + 1) / 2 / H,
                        (xs.max() + 1 - xs.min()) / W, (ys.max() + 1 - ys.min()) / H])  # fmt: skip
        if not new:
            continue
        keep = []
        for c, cx, cy, w, h in rows:
            x1, y1, x2, y2 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)
            area = max(1, (x2 - x1) * (y2 - y1))
            if cover[max(0, y1) : y2, max(0, x1) : x2].sum() / area <= 0.6:
                keep.append([c, cx, cy, w, h])
        stem = f"cp_{j:05d}"
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(di / f"{stem}.jpg"))
        (dl / f"{stem}.txt").write_text("\n".join(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}" for r in keep + new),
                                        encoding="utf-8")  # fmt: skip
        cnt.update(int(r[0]) for r in new)
        out.append(str(di / f"{stem}.jpg"))
        if len(out) <= 12:
            preview(img, [r for r in keep + new], d / "preview" / f"{stem}.jpg", blur="__" in Path(b).stem)
    (d / "list.txt").write_text("\n".join(out), encoding="utf-8")
    jsave(d / "info.json", {"instances": len(insts), "images": len(out), "pasted": {NU_NAMES[c]: n for c, n in cnt.items()}})
    status(p.out, f"{name}: {len(out)} ảnh dán {dict(cnt)}")


def preview(img, rows, path: Path, blur: bool) -> None:
    """Ảnh xem thử có vẽ box; ảnh dashcam: che ô biển số (synth_glare.blur_plates) trước khi gửi ra ngoài."""
    import cv2

    H, W = img.shape[:2]
    boxes = [[int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H), NU_NAMES[int(c)]]
             for c, cx, cy, w, h in rows]  # fmt: skip
    im = img.copy()
    if blur:
        from synth_glare import blur_plates

        im = blur_plates(im, boxes)
    for x1, y1, x2, y2, n in boxes:
        cv2.rectangle(im, (x1, y1), (x2, y2), (60, 220, 60), 2)
        cv2.putText(im, n, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 60), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = 960 / max(W, 1)
    cv2.imencode(".jpg", cv2.resize(im, (int(W * s), int(H * s))), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(path))


# ---------------------------------------------------------------- A4: ngày -> đêm có nhãn (InstructPix2Pix)
def prep_a4(a, p: P, name: str) -> None:
    """Ảnh nuImages ban ngày có nhãn thật -> ảnh đêm bằng InstructPix2Pix (timbrooks/instruct-pix2pix, diffusers),
    10 bước, chiều cao 512 rồi phóng về cỡ gốc. Giữ nhãn (box không đổi vì ảnh không đổi bố cục). Ảnh ra còn sáng
    (trung bình >= 85) thì bỏ."""
    import cv2
    import numpy as np
    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline
    from PIL import Image

    d = run_dir(p, name)
    rng = random.Random(0)
    src, _ = g2_lists(p)
    n = 8 if a.smoke else int(jload(d / "run.json").get("n", 3000))
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained("timbrooks/instruct-pix2pix", torch_dtype=torch.float16,
                                                                  safety_checker=None)  # fmt: skip
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda" if a.device != "cpu" else "cpu")
    pipe.set_progress_bar_config(disable=True)
    di, dl = d / "images" / "train", d / "labels" / "train"
    di.mkdir(parents=True, exist_ok=True)
    dl.mkdir(parents=True, exist_ok=True)
    out, tried, dropped = [], 0, 0
    pool = rng.sample(src, min(len(src), n * 3))
    g = torch.Generator(device="cpu").manual_seed(0)
    t0 = time.time()
    prompts = ["make it night time, dark sky, street lights and car headlights on",
               "turn it into a dark night scene with glaring headlights and street lamps"]  # fmt: skip
    for b in pool:
        if len(out) >= n:
            break
        img = cv2.imdecode(np.fromfile(b, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.mean() < 90 or not yolo_rows(b):  # chỉ ảnh ban ngày có nhãn
            continue
        tried += 1
        H, W = img.shape[:2]
        h = 512
        w = int(round(W * h / H / 8) * 8)
        small = Image.fromarray(cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB))
        wait_for_worker(p, name)
        res = pipe(prompts[tried % 2], image=small, num_inference_steps=10, image_guidance_scale=1.5, guidance_scale=7.0,
                   generator=g).images[0]  # fmt: skip
        night = cv2.resize(cv2.cvtColor(np.asarray(res), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_CUBIC)
        if night.mean() >= 85:
            dropped += 1
            continue
        stem = f"n2d_{len(out):05d}"
        cv2.imencode(".jpg", night, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(di / f"{stem}.jpg"))
        lab = Path(b.replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
        shutil.copyfile(lab, dl / f"{stem}.txt")
        out.append(str(di / f"{stem}.jpg"))
        if len(out) <= 12:
            pv = np.hstack([cv2.resize(img, (640, int(640 * H / W))), cv2.resize(night, (640, int(640 * H / W)))])
            (d / "preview").mkdir(exist_ok=True)
            cv2.imencode(".jpg", pv, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(d / "preview" / f"{stem}.jpg"))
        if len(out) % 200 == 0:
            status(p.out, f"{name}: {len(out)}/{n} ảnh đêm ({(time.time() - t0) / max(1, tried):.2f} s/ảnh, bỏ {dropped})")
    (d / "list.txt").write_text("\n".join(out), encoding="utf-8")
    jsave(d / "info.json", {"images": len(out), "tried": tried, "dropped_bright": dropped,
                            "sec_per_img": round((time.time() - t0) / max(1, tried), 2), "model": "timbrooks/instruct-pix2pix"})  # fmt: skip
    status(p.out, f"{name}: {len(out)} ảnh đêm, bỏ {dropped} ảnh còn sáng")


# ---------------------------------------------------------------- A8: test-time adaptation
def step_tta(a, p: P, name: str) -> None:
    from da_trainers import adabn, tent

    wait_for_worker(p, name)
    d = run_dir(p, name)
    bdd = jload(p.gen / "sets" / "bdd.json")
    night = [p.remap(v) for k, v in bdd["images"].items() if bdd["attrs"][k]["timeofday"] == "night"]
    rng = random.Random(0)
    streams = {"bddnight": rng.sample(night, min(len(night), 8 if a.smoke else 2000))}
    fr = d / "phan1_frames"
    if not fr.exists() or not any(fr.iterdir()):
        extract(p.phan1_video, fr, 2.0)
    streams["phan1"] = [str(x) for x in sorted(fr.glob("*.jpg"))][: 8 if a.smoke else None]  # khung không nhãn của phan 1
    info = {"note": "TTA đổi mô hình theo từng miền đích: đi ngược ràng buộc 'một mô hình chung'"}
    for method in ("adabn", "tent"):
        for sname, imgs in streams.items():
            tag = f"{method}-{sname}"
            w = d / f"{tag}.pt"
            if not w.exists():
                t0 = time.time()
                (adabn if method == "adabn" else tent)(str(p.g2), imgs, str(w), device=a.device,
                                                        imgsz=320 if a.smoke else 1280)  # fmt: skip
                info[f"{tag}_sec"] = round(time.time() - t0, 1)
                info[f"{tag}_ms_per_img"] = round((time.time() - t0) * 1000 / max(1, len(imgs)), 1)
            jsave(d / "info.json", info)
            sets = ["bdd", "nuimg"] if sname == "bddnight" else ["phan1", "nuimg"]
            preds = {}
            for s in sets:
                f = d / "preds_" / tag / f"{s}.json"
                if not f.exists():
                    sub(a, "predict", f"{name}/preds_/{tag}", s, str(w))
                    src = run_dir(p, f"{name}/preds_/{tag}") / "preds" / f"{s}.json"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(src, f)
                preds[s] = jload(f)
            row = score_preds(p, preds, a.smoke)
            row["name"] = f"{name}:{tag}"
            jsave(d / f"row_{tag}.json", row)
            status(p.out, f"{name} {tag}: {row}")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--final", default="<HOME>/Desktop/Final")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--data-drive", default="E:", help="ổ đĩa hiện chứa Data (trước là D:)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--nu-val", default=None, help="thư mục ảnh nuImages val (mặc định <ổ>/Data/nuimages_yolo/images/val)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("cmd", choices=["queue", "run", "train", "predict", "prep_a2", "prep_a3", "prep_a4", "prep_al", "tta", "summary"])
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    p = P(a)
    p.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "queue":
        return cmd_queue(a, p)
    if a.cmd == "summary":
        return write_summary(p)
    if a.cmd == "run":
        return cmd_run(a, p, a.args[0])
    if a.cmd == "train":
        return step_train(a, p, a.args[0])
    if a.cmd == "predict":
        return step_predict(a, p, *a.args)
    if a.cmd == "tta":
        return step_tta(a, p, a.args[0])
    prep = {"prep_a2": prep_a2, "prep_a3": prep_a3, "prep_a4": prep_a4, "prep_al": prep_al}
    return prep[a.cmd](a, p, a.args[0])


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
