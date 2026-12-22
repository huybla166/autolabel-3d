"""RAG cho bước QA 2D (không train detector): kho ngữ cảnh của dự án = quy tắc theo lớp (docs/annotation_guideline.md)
+ box người duyệt đã duyệt / sửa. Người duyệt được mô phỏng bằng nhãn có sẵn: kho = N box detector (điểm thấp trước, như
hàng đợi rủi ro của QA) mang lớp đúng theo nhãn.

    B1  kNN kiểm lớp: embedding DINOv2 (facebook/dinov2-base) của vùng cắt quanh box, k = 5 láng giềng trong kho;
        đề xuất sửa lớp khi >= 60% trọng số (độ giống) thuộc một lớp khác lớp detector và láng giềng gần nhất giống >= 0,5
        (ngưỡng định trước, không dò trên phần chấm).
    B2  VLM Qwen3-VL-8B kiểm lớp: (a) hỏi chay, (b) + quy tắc chữ, (c) + quy tắc + 3 vùng cắt mẫu gần nhất trong kho.
    B3  Prompt bằng ảnh mẫu cho YOLOE (visual prompt) trên YOLOE gốc; g2 không còn nhánh SAVPE (đã xoá khi fine-tune).
    B4  Quy tắc "xe máy chở hàng cồng kềnh: box bao cả hàng": tìm ca thật trong video Việt Nam (trừ phan 1).

Hai bộ: (i) BDD — kho từ BDD train ban đêm (E:/Data/bdd_night), chấm trên 2.000 ảnh BDD val (seed 0);
(ii) phan 1 chia theo thời gian — kho từ 0–29 s, chấm 30–59 s. Kho tăng dần 0 / 20 / 50 / 200 box.
Gọi từ hàng đợi da_more.py (dòng `B1 rag b=b1`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from generalize import BDD_CLS, evaluate  # noqa: E402
from self_train import NU_NAMES, iou  # noqa: E402

SIZES = (0, 20, 50, 200)
K, SHARE, SIM = 5, 0.6, 0.5
VEH6 = [NU_NAMES[c] for c in BDD_CLS]  # car truck bus pedestrian bicycle motorcycle
CLS_Q = ("Dashcam crop. What road user is at the CENTER of this crop? Answer with exactly one word from: "
         + ", ".join(VEH6) + ".")  # fmt: skip
RULES = (
    "Labeling rules: motorcycle = motorbike or scooter (incl. electric scooter), box includes rider and any cargo; "
    "bicycle = human-powered pedal bike incl. its rider; pedestrian = person on foot (a person riding is part of the "
    "vehicle); car = sedan, SUV, van, taxi; truck = lorry or pickup or any vehicle with a cargo box; bus = coach or city "
    "bus with many passenger windows. At night a single round headlight about 1 m high is a motorcycle; two wide-apart "
    "headlights is a car or larger. "
)


class Ctx:
    def __init__(self, a):
        self.final = Path(a.final)
        self.out = (Path(a.out) if a.out else self.final / "results" / "da_rag") / a.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.gen = self.final / "results" / "generalize"
        self.phan1 = self.final / "results" / "vn_label_phan1"
        self.drive = a.data_drive.rstrip("\\/")
        self.device = a.device
        self.smoke = a.smoke
        self.repo = Path(a.repo) if a.repo else HERE.parent
        self.g2 = self.repo / "weights" / "yoloe-26l-multidomain-1280.pt"
        self.da = self.out.parent

    def remap(self, s: str) -> str:
        s = str(s)
        return self.drive + s[2:] if s.startswith(("D:\\Data", "D:/Data")) else s

    def say(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(self.out / "rag.status", "a", encoding="utf-8") as f:
            f.write(line + "\n")


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jsave(p, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def imread(p):
    import cv2
    import numpy as np

    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def crop(img, b, pad=0.15, out=224):
    """Vùng cắt vuông quanh box (thêm 15% ngữ cảnh), RGB PIL."""
    import cv2
    from PIL import Image

    h, w = img.shape[:2]
    x1, y1, x2, y2 = b
    s = max(x2 - x1, y2 - y1) * (1 + pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1, Y1, X2, Y2 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    c = img[Y1:max(Y2, Y1 + 2), X1:max(X2, X1 + 2)]
    if max(c.shape[:2]) < out:
        f = out / max(c.shape[:2])
        c = cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------- box của hai bộ
def match_boxes(preds, gts, w=1.0, h=1.0, thr=0.3):
    """Box detector (điểm >= thr) trùng một GT (IoU >= 0,5, bất kể lớp) -> [(xyxy px, lớp det, điểm, lớp GT)]."""
    out = []
    for p in preds:
        if p[4] < thr or int(p[5]) not in BDD_CLS:
            continue
        best, g = 0.5, None
        for q in gts:
            v = iou(p, q)
            if v >= best:
                best, g = v, q
        if g is not None and int(g[4]) in BDD_CLS:
            out.append(([p[0] * w, p[1] * h, p[2] * w, p[3] * h], int(p[5]), float(p[4]), int(g[4])))
    return out


def bdd_eval_boxes(c: Ctx) -> list[dict]:
    f = c.out.parent / "_rag_cache" / "bdd_eval.json"
    if f.exists():
        return jload(f)
    d = jload(c.gen / "sets" / "bdd.json")
    pr = jload(c.gen / "preds" / "g2__bdd.json")
    stems = sorted(random.Random(0).sample(sorted(d["images"]), min(len(d["images"]), 40 if c.smoke else 2000)))
    out = []
    for s in stems:
        for b, dc, sc, gc in match_boxes(pr.get(s, []), d["labels"][s], 1280, 720):
            out.append({"img": c.remap(d["images"][s]), "box": b, "det": dc, "score": sc, "gt": gc, "key": s})
    f.parent.mkdir(parents=True, exist_ok=True)
    jsave(f, out)
    return out


def bdd_store_boxes(c: Ctx) -> list[dict]:
    """Kho BDD: chạy g2 trên 1.500 ảnh BDD train ban đêm (seed 0), ghép nhãn thật; xếp điểm thấp trước."""
    f = c.out.parent / "_rag_cache" / "bdd_store.json"
    if f.exists():
        return jload(f)
    from ultralytics import YOLOE

    lst = [c.remap(x) for x in (Path(c.drive + "/Data/bdd_night") / "train.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    imgs = random.Random(0).sample(lst, min(len(lst), 30 if c.smoke else 1500))
    src = c.out / "store_src.txt"
    src.write_text("\n".join(imgs), encoding="utf-8")
    out = []
    for r in YOLOE(str(c.g2)).predict(str(src), imgsz=1280, conf=0.3, batch=2 if c.smoke else 16, device=c.device, half=c.device != "cpu",
                                      verbose=False, stream=True):  # fmt: skip
        b = r.boxes
        preds = [[*q, s, int(k)] for q, s, k in zip(b.xyxyn.tolist(), b.conf.tolist(), b.cls.tolist())]
        lab = Path(r.path.replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
        gts = []
        for ln in lab.read_text(encoding="utf-8").splitlines() if lab.exists() else []:
            v = ln.split()
            k, cx, cy, w, h = int(v[0]), *map(float, v[1:5])
            gts.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, k])
        H, W = r.orig_shape
        for bb, dc, sc, gc in match_boxes(preds, gts, W, H):
            out.append({"img": r.path, "box": bb, "det": dc, "score": sc, "gt": gc})
    out.sort(key=lambda x: x["score"])
    f.parent.mkdir(parents=True, exist_ok=True)
    jsave(f, out)
    return out


def phan1_boxes(c: Ctx) -> tuple[list[dict], list[dict]]:
    """(kho 0–29 s, chấm 30–59 s) từ dự đoán g2 trên keyframe phan 1 (lượt g2 của da_more.py) và nhãn tay."""
    labels = jload(c.phan1 / "labels_phan1.json")
    pr = jload(c.da / "g2" / "preds" / "phan1.json")
    store, ev = [], []
    for k, boxes in labels.items():
        gts = [[*g[:4], NU_NAMES.index(g[4])] for g in boxes if g[4] != "ignore"]
        img = str(c.phan1 / "kf" / f"{int(k):05d}.jpg")
        for b, dc, sc, gc in match_boxes(pr.get(f"{int(k):05d}", []), gts):
            (store if int(k) < 300 else ev).append({"img": img, "box": b, "det": dc, "score": sc, "gt": gc, "key": k})
    store.sort(key=lambda x: x["score"])
    return store, ev


# ---------------------------------------------------------------- B1 kNN
class Embedder:
    def __init__(self, device: str):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.dev = "cpu" if device == "cpu" else "cuda:0"
        self.proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self.model = AutoModel.from_pretrained("facebook/dinov2-base", dtype=torch.float16 if self.dev != "cpu" else torch.float32)
        self.model = self.model.to(self.dev).eval()

    def __call__(self, items: list[dict], bs: int = 64):
        import numpy as np

        cache: dict = {}
        vecs = []
        for i in range(0, len(items), bs):
            ims = []
            for it in items[i : i + bs]:
                if it["img"] not in cache:
                    cache.clear()
                    cache[it["img"]] = imread(it["img"])
                ims.append(crop(cache[it["img"]], it["box"]))
            x = self.proc(images=ims, return_tensors="pt")["pixel_values"].to(self.dev, self.model.dtype)
            with self.torch.inference_mode():
                v = self.model(pixel_values=x).pooler_output.float()
            v = self.torch.nn.functional.normalize(v, dim=1)
            vecs.append(v.cpu().numpy())
        return np.concatenate(vecs) if vecs else np.zeros((0, 768), "float32")


def knn_suggest(q, store_vecs, store_lab):
    """Lớp đề xuất hoặc None (k = 5, trọng số = độ giống cosin)."""
    import numpy as np

    if len(store_lab) == 0:
        return None
    sims = store_vecs @ q
    idx = np.argsort(-sims)[: min(K, len(store_lab))]
    if sims[idx[0]] < SIM:
        return None
    w: dict[int, float] = {}
    for i in idx:
        w[store_lab[i]] = w.get(store_lab[i], 0.0) + max(0.0, float(sims[i]))
    lab, s = max(w.items(), key=lambda x: x[1])
    return lab if s / max(sum(w.values()), 1e-9) >= SHARE else None


def tally(ev: list[dict], sugg: list) -> dict:
    wrong = sum(1 for e in ev if e["det"] != e["gt"])
    flagged = [(e, s) for e, s in zip(ev, sugg, strict=True) if s is not None and s != e["det"]]
    fixed = sum(1 for e, s in flagged if e["det"] != e["gt"] and s == e["gt"])
    broke = sum(1 for e, s in flagged if e["det"] == e["gt"])
    return {"boxes": len(ev), "det_wrong": wrong, "flagged": len(flagged), "fixed": fixed, "broke": broke,
            "wrong_suggestion": len(flagged) - fixed - broke, "net": fixed - broke}  # fmt: skip


def low_subset(c: Ctx, ev: list[dict]) -> list[int]:
    """Box điểm < 0,5 (cùng tập kích hoạt với qa.vlm.classify), lấy mẫu 300 (seed 0)."""
    idx = [i for i, e in enumerate(ev) if e["score"] < 0.5]
    return sorted(random.Random(0).sample(idx, min(len(idx), 6 if c.smoke else 300)))


def run_b1(c: Ctx) -> dict:
    import numpy as np
    import torch

    res = {}
    emb = Embedder(c.device)
    for bench, (store, ev) in {"bdd": (bdd_store_boxes(c), bdd_eval_boxes(c)), "phan1": phan1_boxes(c)}.items():
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        ev_v = emb(ev)
        ms = (time.time() - t0) * 1000 / max(1, len(ev))
        st_all = store[: max(SIZES)]
        st_v = emb(st_all)
        rows = {}
        for n in SIZES:
            sv, sl = st_v[:n], [s["gt"] for s in st_all[:n]]
            sugg = [knn_suggest(q, sv, sl) for q in ev_v]
            rows[n] = tally(ev, sugg) | {"store_actual": min(n, len(st_all))}
            c.say(f"B1 {bench} kho {n}: {rows[n]}")
            low = low_subset(c, ev)  # cùng 300 box điểm < 0,5 mà B2 hỏi VLM, để so B1 với B2 trên một tập
            rows[f"{n}@low"] = tally([ev[i] for i in low], [sugg[i] for i in low]) | {"store_actual": min(n, len(st_all))}
            c.say(f"B1 {bench} kho {n} (box điểm < 0,5 như B2): {rows[f'{n}@low']}")
        res[bench] = {"by_store": rows, "ms_per_box_embed": round(ms, 2),
                      "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0,
                      "store_available": len(store)}  # fmt: skip
        np.save(c.out / f"{bench}_ev.npy", ev_v)
        np.save(c.out / f"{bench}_store.npy", st_v)
    return res


# ---------------------------------------------------------------- B2 VLM
class VLM:
    def __init__(self, name: str = "Qwen/Qwen3-VL-8B-Instruct"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda:0").eval()

    def ask(self, content: list, max_new: int = 8) -> str:
        with self.torch.inference_mode():
            msgs = [{"role": "user", "content": content}]
            inp = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                return_tensors="pt").to("cuda:0")  # fmt: skip
            out = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False)
            return self.proc.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)[0]


def word(ans: str) -> int | None:
    a = ans.strip().lower()
    for nm in sorted(VEH6, key=len, reverse=True):
        if re.search(rf"\b{nm}\b", a):
            return NU_NAMES.index(nm)
    if any(x in a for x in ("scooter", "motorbike", "moped")):
        return NU_NAMES.index("motorcycle")
    return None


def run_b2(c: Ctx) -> dict:
    import numpy as np
    import torch

    b1 = c.da / "B1"
    vlm = VLM()
    res = {}
    for bench in ("bdd", "phan1"):
        store, ev = (bdd_store_boxes(c), bdd_eval_boxes(c)) if bench == "bdd" else phan1_boxes(c)
        ev_v = np.load(b1 / f"{bench}_ev.npy")
        st_v = np.load(b1 / f"{bench}_store.npy")
        idx = low_subset(c, ev)
        sub = [ev[i] for i in idx]
        modes = [("plain", 0), ("rules", 0)] + [(f"rules+ex{n}", n) for n in SIZES if n]
        rows = {}
        for mode, n in modes:
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            sugg = []
            img_cache: dict = {}
            for i, e in zip(idx, sub, strict=True):
                if e["img"] not in img_cache:
                    img_cache = {e["img"]: imread(e["img"])}
                target = crop(img_cache[e["img"]], e["box"], 0.6, 336)
                content = []
                if n:
                    sims = st_v[: min(n, len(st_v))] @ ev_v[i]
                    for j in np.argsort(-sims)[:3]:
                        s = store[int(j)]
                        content += [{"type": "image", "image": crop(imread(s["img"]), s["box"], 0.6, 336)},
                                    {"type": "text", "text": f"Example: this is a {NU_NAMES[s['gt']]}."}]  # fmt: skip
                q = (RULES if mode != "plain" else "") + ("Now the new crop. " if n else "") + CLS_Q
                content += [{"type": "image", "image": target}, {"type": "text", "text": q}]
                sugg.append(word(vlm.ask(content)))
            sec = (time.time() - t0) / max(1, len(sub))
            rows[mode] = tally(sub, sugg) | {"sec_per_box": round(sec, 3),
                                             "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}  # fmt: skip
            c.say(f"B2 {bench} {mode}: {rows[mode]}")
        res[bench] = {"boxes_checked": len(sub), "by_mode": rows}
    return res


# ---------------------------------------------------------------- B3 YOLOE visual prompt
def run_b3(c: Ctx) -> dict:
    import cv2
    import numpy as np
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor, YOLOEVPSegPredictor

    base = c.final / "P-130" / "yoloe-26l-seg.pt"
    base = str(base) if base.exists() else "yoloe-26l-seg.pt"
    res = {"g2": "không dùng được: bản fine-tune đã xoá nhánh SAVPE (YOLOEPETrainer del savpe), chỉ còn đầu phân lớp theo chữ"}
    d = jload(c.gen / "sets" / "bdd.json")
    stems = sorted(random.Random(1).sample(sorted(d["images"]), min(len(d["images"]), 20 if c.smoke else 500)))
    for bench in ("bdd", "phan1"):
        store, ev = (bdd_store_boxes(c), bdd_eval_boxes(c)) if bench == "bdd" else phan1_boxes(c)
        if bench == "bdd":
            imgs = {s: c.remap(d["images"][s]) for s in stems}
        else:
            imgs = {f"{int(k):05d}": str(c.phan1 / "kf" / f"{int(k):05d}.jpg") for k in {e["key"] for e in ev}}
        rows = {}
        # Ảnh mẫu cho visual prompt: kho lấy ngẫu nhiên (seed 0) chứ không lấy box điểm thấp trước như B1 / B2 (box điểm
        # thấp thường nhỏ, tối: làm ảnh mẫu tồi); trong kho n box, mosaic chọn box lớn nhất của mỗi lớp.
        vp_store = random.Random(0).sample(store, len(store))
        for n in (0, *[x for x in SIZES if x]):
            m = YOLOE(base)
            src = c.out / f"src_{bench}.txt"  # danh sách ảnh qua tệp: truyền list thẳng thì Ultralytics gộp cả list thành một lô
            src.write_text("\n".join(imgs.values()), encoding="utf-8")
            t0 = time.time()
            preds = {}
            lab = list(BDD_CLS)  # chỉ số đầu ra -> lớp nuImages
            if n == 0:  # prompt chữ (zero-shot) để so
                m.set_classes(VEH6, m.get_text_pe(VEH6))
                gen = m.predict(src, imgsz=1280, conf=0.01, batch=4, device=c.device, verbose=False, stream=True)
            else:
                ex = vp_store[:n]
                canvas, boxes, cls = mosaic(sorted(ex, key=lambda e: -(e["box"][2] - e["box"][0]) * (e["box"][3] - e["box"][1])))
                if len(set(cls)) < 2:
                    rows[n] = {"skip": "kho quá ít lớp"}
                    continue
                cv2.imwrite(str(c.out / f"vp_{bench}_{n}.jpg"), canvas) if bench == "bdd" else None
                uniq = sorted(set(cls))  # Ultralytics đánh số lớp VP theo thứ tự các lớp có mặt (torch.unique)
                lab = [BDD_CLS[u] for u in uniq]
                cls = [uniq.index(x) for x in cls]
                gen = m.predict(src, refer_image=canvas, batch=4, imgsz=1280, conf=0.01, device=c.device,
                                visual_prompts={"bboxes": np.array(boxes, "float32"), "cls": np.array(cls)},
                                predictor=YOLOEVPSegPredictor if m.task == "segment" else YOLOEVPDetectPredictor,
                                verbose=False, stream=True)  # fmt: skip
            by_path = {str(Path(v)).replace("\\", "/").lower(): k for k, v in imgs.items()}
            for r in gen:  # Ultralytics sắp xếp lại danh sách ảnh: lấy khoá theo đường dẫn, không theo thứ tự
                k = by_path.get(str(Path(r.path)).replace("\\", "/").lower(), Path(r.path).stem)
                if k not in imgs:
                    continue
                b = r.boxes
                xy = b.xyxyn if bench == "bdd" else b.xyxy
                preds[k] = [[*q, s, lab[int(cc)]] for q, s, cc in zip(xy.tolist(), b.conf.tolist(), b.cls.tolist())]
            sec = (time.time() - t0) / max(1, len(imgs))
            if bench == "bdd":
                e = evaluate(preds, {s: d["labels"][s] for s in stems}, BDD_CLS)
                rows[n] = {"AP50": e["mAP50"], "per_class": {k: v["ap50"] for k, v in e["per_class"].items()}, "sec_per_img": round(sec, 3)}
            else:
                sys.path.insert(0, str(HERE))
                from da_more import phan1_score

                class _P:  # chỉ cần .phan1
                    phan1 = c.phan1

                ph = phan1_score(_P, {k: [[*q[:4], q[4], q[5]] for q in v] for k, v in preds.items()}, 0.30,
                                 keys=[str(int(k)) for k in imgs])  # fmt: skip
                rows[n] = ph | {"sec_per_img": round(sec, 3)}
            c.say(f"B3 {bench} {'chữ' if n == 0 else f'ảnh mẫu {n}'}: {rows[n]}")
        if bench == "bdd":  # g2 trên cùng 500 ảnh để so
            g2p = jload(c.gen / "preds" / "g2__bdd.json")
            rows["g2_text"] = {"AP50": evaluate({s: g2p.get(s, []) for s in stems}, {s: d["labels"][s] for s in stems}, BDD_CLS)["mAP50"]}
        res[bench] = rows
    return res


def mosaic(ex: list[dict], side: int = 1280, cells: int = 4):
    """Ghép tối đa cells x cells vùng cắt (box giữa ô) thành một ảnh tham chiếu cho visual prompt."""
    import cv2
    import numpy as np

    by_cls: dict[int, list] = {}
    for e in ex:
        by_cls.setdefault(e["gt"], []).append(e)
    order = []
    while len(order) < min(len(ex), cells * cells) and any(by_cls.values()):  # xoay vòng các lớp cho đều
        for k in list(by_cls):
            if by_cls[k] and len(order) < cells * cells:
                order.append(by_cls[k].pop(0))
    cs = side // cells
    canvas = np.zeros((side, side, 3), np.uint8)
    boxes, cls = [], []
    for i, e in enumerate(order):
        img = imread(e["img"])
        x1, y1, x2, y2 = e["box"]
        bw, bh = x2 - x1, y2 - y1
        s = max(bw, bh) * 1.3
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        X1, Y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        X2, Y2 = int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))
        patch = img[Y1:Y2, X1:X2]
        f = cs / max(patch.shape[:2])
        patch = cv2.resize(patch, (max(1, int(patch.shape[1] * f)), max(1, int(patch.shape[0] * f))))
        ox, oy = (i % cells) * cs, (i // cells) * cs
        canvas[oy : oy + patch.shape[0], ox : ox + patch.shape[1]] = patch
        boxes.append([ox + (x1 - X1) * f, oy + (y1 - Y1) * f, ox + (x2 - X1) * f, oy + (y2 - Y1) * f])
        cls.append(BDD_CLS.index(e["gt"]))
    return canvas, boxes, cls


# ---------------------------------------------------------------- B4 hàng cồng kềnh
def run_b4(c: Ctx) -> dict:
    """Ứng viên "xe máy chở hàng cồng kềnh": box xe máy của g2 (điểm >= 0,3, cao >= 90 px) rộng bất thường (rộng / cao
    >= 0,9) trên frame dashcam Việt Nam (12 video đã cắt + 6 video Drive, không có phan 1). Xuất bảng ảnh (đã che biển
    số) để người xem đếm ca thật; nếu < 20 ca thì chỉ báo thiếu dữ liệu và demo định tính."""
    import cv2
    import numpy as np
    from synth_glare import blur_plates
    from ultralytics import YOLOE

    frames = sorted((c.final / "results" / "self_train_dashcam" / "frames").glob("*.jpg"))
    frames += sorted((c.da / "prep_a2" / "frames").glob("*.jpg"))
    frames = [f for f in frames if "phan 1" not in f.name.lower()]
    if c.smoke:
        frames = frames[:20]
    lst = c.out / "b4_frames.txt"
    lst.write_text("\n".join(map(str, frames)), encoding="utf-8")
    cand = []
    for r in YOLOE(str(c.g2)).predict(str(lst), imgsz=1280, conf=0.1, batch=2 if c.smoke else 16, device=c.device, half=c.device != "cpu",
                                      verbose=False, stream=True):  # fmt: skip
        allb = [[*map(int, q), NU_NAMES[int(k)]] for q, k in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist())]
        for q, s, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            w, h = q[2] - q[0], q[3] - q[1]
            if s >= 0.3 and int(k) == 7 and h >= 90 and w / h >= 0.9:
                cand.append({"img": r.path, "box": q, "score": s, "ratio": round(w / h, 2), "all": allb})
    cand.sort(key=lambda x: -x["ratio"])
    cand = cand[:80]
    tiles = []
    for i, e in enumerate(cand):
        img = imread(e["img"])
        img = blur_plates(img, e["all"])  # che biển của mọi xe trong khung, không chỉ xe ứng viên
        t = np.asarray(crop(img, e["box"], 0.5, 256).resize((256, 256)))[:, :, ::-1].copy()
        cv2.putText(t, f"{i} r{e['ratio']}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        tiles.append(t)
    for s in range(0, len(tiles), 40):
        part = tiles[s : s + 40]
        while len(part) % 8:
            part.append(np.zeros((256, 256, 3), np.uint8))
        rows = [np.hstack(part[i : i + 8]) for i in range(0, len(part), 8)]
        cv2.imwrite(str(c.out / f"b4_sheet_{s // 40}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    jsave(c.out / "b4_candidates.json", cand)
    return {"frames": len(frames), "candidates": len(cand), "note": "cần người xem bảng ảnh để đếm ca thật"}


# ---------------------------------------------------------------- tóm tắt
def write_md(c: Ctx, which: str, res: dict) -> None:
    md = [f"## RAG {which.upper()} ({c.out.name})", ""]
    if which == "b1":
        md += ["| Bộ | Kho | Box | Detector sai lớp | Cờ | Sửa đúng | Làm hỏng | Đề xuất sai | Ròng |", "|---|---|---|---|---|---|---|---|---|"]
        for bench, r in res.items():
            for n, x in r["by_store"].items():
                md.append(f"| {bench} | {n} (thực {x['store_actual']}) | {x['boxes']} | {x['det_wrong']} | {x['flagged']} | {x['fixed']} | "
                          f"{x['broke']} | {x['wrong_suggestion']} | {x['net']:+d} |")  # fmt: skip
            md.append(f"| {bench} | thời gian | {r['ms_per_box_embed']} ms/box, VRAM {r['vram_gb']} GB | | | | | | |")
    elif which == "b2":
        md += ["| Bộ | Cách | Box | Detector sai lớp | Cờ | Sửa đúng | Làm hỏng | Đề xuất sai | s/box | VRAM GB |", "|---|---|---|---|---|---|---|---|---|---|"]
        for bench, r in res.items():
            for mode, x in r["by_mode"].items():
                md.append(f"| {bench} | {mode} | {x['boxes']} | {x['det_wrong']} | {x['flagged']} | {x['fixed']} | {x['broke']} | "
                          f"{x['wrong_suggestion']} | {x['sec_per_box']} | {x['vram_gb']} |")  # fmt: skip
    else:
        md += ["```", json.dumps(res, ensure_ascii=False, indent=1), "```"]
    (c.out / "rag_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--final", default="<HOME>/Desktop/Final")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--nu-val", default=None)
    ap.add_argument("--data-drive", default="E:")
    ap.add_argument("--device", default="0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", required=True)
    ap.add_argument("--b", required=True, choices=["b1", "b2", "b3", "b4"])
    a, _ = ap.parse_known_args()
    c = Ctx(a)
    t0 = time.time()
    res = {"b1": run_b1, "b2": run_b2, "b3": run_b3, "b4": run_b4}[a.b](c)
    res["_hours"] = round((time.time() - t0) / 3600, 2)
    jsave(c.out / "rag.json", res)
    write_md(c, a.b, {k: v for k, v in res.items() if not k.startswith("_")})
    c.say(f"===== {a.b} xong sau {res['_hours']} giờ =====")


if __name__ == "__main__":
    main()
