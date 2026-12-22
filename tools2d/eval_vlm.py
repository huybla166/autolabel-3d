"""Thử nhanh VLM nhỏ (Florence-2; PaliGemma 2 khi máy có quyền tải) cho ba việc QA / gợi ý của mentor cần:

    python tools2d/eval_vlm.py --dataroot ..\\v1.0-trainval --models florence-community/Florence-2-base

A. Vẽ box theo cụm từ trên ảnh đầy đủ (dev, CAM_FRONT): P / R / F1 ở IoU 0.5 — cùng GT và cách khớp với eval2d.py.
   Model không trả confidence nên không có mAP.
B. Kiểm lớp trên vùng cắt quanh box GT (held-out, tối đa --per-class vật mỗi lớp, cao >= --min-h px): tỉ lệ gọi đúng lớp.
C. Câu hỏi theo quy tắc trên vùng cắt: "xe hai bánh này có người ngồi không" (GT = attribute cycle.with_rider của
   nuScenes). Đây là bài thay thế cho "xe có chở hàng không" vì nuScenes không có nhãn hàng hoá.

Ghi eval/results/vlm_spike.json (gộp vào file cũ theo tên model).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SYN = {
    "motorbike": "motorcycle", "moped": "motorcycle", "motor scooter": "motorcycle", "minibike": "motorcycle",
    "man": "pedestrian", "woman": "pedestrian", "people": "pedestrian", "boy": "pedestrian", "girl": "pedestrian",
    "human": "pedestrian", "child": "pedestrian", "bike": "bicycle", "lorry": "truck", "minivan": "car",
    "taxi": "car", "jeep": "car", "sedan": "car", "vehicle": "car", "cone": "traffic_cone", "pylon": "traffic_cone",
    "fence": "barrier", "guardrail": "barrier", "jersey barrier": "barrier", "crane": "construction_vehicle",
    "tractor": "construction_vehicle", "forklift": "construction_vehicle", "semi": "truck", "coach": "bus",
}  # fmt: skip
RIDER_WORDS = {"person", "man", "woman", "rider", "riding", "people", "boy", "girl", "cyclist", "motorcyclist",
               "someone", "biker", "men", "women", "guy", "driver", "he", "she"}  # fmt: skip
QUESTION_CLASS = ("Which one is the main object: car, truck, bus, trailer, construction vehicle, pedestrian, bicycle, "
                  "motorcycle, traffic cone, or barrier?")  # fmt: skip
QUESTION_RIDER = "Is a person riding or sitting on this bike? Answer yes or no."


def to_class(det, text: str) -> str | None:
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", text.lower())).strip()
    if not t:
        return None
    if not any(re.search(rf"\b{p}\b", t) for p in det.prompt_to_class):
        for k, v in SYN.items():
            if re.search(rf"\b{k}\b", t):
                return v
    return det.phrase_to_class(t)


class Florence:
    def __init__(self, model_id: str, fp32: bool = False):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self.torch, self.id, self.last = torch, model_id, ""
        self.dtype = torch.float32 if fp32 else torch.float16
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = Florence2ForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype).to("cuda").eval()

    def gen(self, image, prompt: str, max_new_tokens: int = 1024) -> str:
        inputs = self.proc(text=prompt, images=image, return_tensors="pt").to("cuda", self.dtype)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=3)
        self.last = self.proc.batch_decode(ids, skip_special_tokens=False)[0]
        return self.last

    def detect(self, image, det, mode: str) -> list[tuple[list[float], str]]:
        if mode == "ovd":  # mỗi lớp một lượt hỏi (prompt đầu của lớp); lớp không có trong ảnh có thể không trả box
            task, res, raws = "<OPEN_VOCABULARY_DETECTION>", [], []
            for phrase in dict.fromkeys(v for v in det.first_prompt.values()):
                parsed = self.proc.post_process_generation(self.gen(image, task + phrase), task=task, image_size=image.size)[task]  # fmt: skip
                raws.append(self.last)
                res += [(b, phrase) for b in parsed["bboxes"]]
            self.last = " || ".join(raws)
            return res
        if mode == "grounding":
            task, prompt = "<CAPTION_TO_PHRASE_GROUNDING>", "<CAPTION_TO_PHRASE_GROUNDING>" + ". ".join(det.prompts) + "."
        else:
            task = prompt = "<OD>"
        parsed = self.proc.post_process_generation(self.gen(image, prompt), task=task, image_size=image.size)[task]
        return list(zip(parsed["bboxes"], parsed["labels"], strict=True))

    def classify(self, crop, box) -> str:
        w, h = crop.size
        loc = "".join(f"<loc_{min(999, max(0, int(v / s * 999)))}>" for v, s in zip(box, (w, h, w, h), strict=True))
        out = self.gen(crop, "<REGION_TO_CATEGORY>" + loc, 32)
        return re.sub(r"<[^>]+>", " ", out).strip()

    def rider(self, crop, box) -> tuple[bool, str]:
        w, h = crop.size
        loc = "".join(f"<loc_{min(999, max(0, int(v / s * 999)))}>" for v, s in zip(box, (w, h, w, h), strict=True))
        out = re.sub(r"<[^>]+>", " ", self.gen(crop, "<REGION_TO_DESCRIPTION>" + loc, 48)).strip()
        return bool(set(re.findall(r"[a-z]+", out.lower())) & RIDER_WORDS), out


class Pali:
    def __init__(self, model_id: str):
        import torch
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        self.torch, self.id, self.last = torch, model_id, ""
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = PaliGemmaForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()

    def gen(self, image, prompt: str, max_new_tokens: int = 256) -> str:
        inputs = self.proc(text="<image>" + prompt, images=image, return_tensors="pt").to("cuda", self.torch.bfloat16)
        n = inputs["input_ids"].shape[-1]
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        self.last = self.proc.decode(ids[0][n:], skip_special_tokens=False)
        return self.last

    def detect(self, image, det, mode: str) -> list[tuple[list[float], str]]:
        w, h = image.size
        out = self.gen(image, "detect " + " ; ".join(det.prompts))
        res = []
        for y1, x1, y2, x2, label in re.findall(r"<loc(\d{4})><loc(\d{4})><loc(\d{4})><loc(\d{4})>\s*([^<;]+)", out):
            res.append(([int(x1) / 1024 * w, int(y1) / 1024 * h, int(x2) / 1024 * w, int(y2) / 1024 * h], label.strip()))
        return res

    def classify(self, crop, box) -> str:
        return re.sub(r"<[^>]+>", " ", self.gen(crop, "answer en " + QUESTION_CLASS, 16)).strip()

    def rider(self, crop, box) -> tuple[bool, str]:
        out = re.sub(r"<[^>]+>", " ", self.gen(crop, "answer en " + QUESTION_RIDER, 8)).strip()
        return out.lower().startswith("yes"), out


def crop_of(image, bbox, margin: float = 0.3, min_side: int = 160):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    mx, my = max(w * margin, (min_side - w) / 2), max(h * margin, (min_side - h) / 2)
    cx1, cy1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    cx2, cy2 = min(image.width, int(x2 + mx)), min(image.height, int(y2 + my))
    return image.crop((cx1, cy1, cx2, cy2)), [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataroot", required=True, type=Path)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--min-h", type=int, default=40)
    ap.add_argument("--max-dev", type=int, default=0, help="chỉ lấy n keyframe dev đầu (0 = hết)")
    ap.add_argument("--skip", nargs="*", default=[], help="A B C")
    ap.add_argument("--modes", nargs="*", default=["grounding", "od", "ovd"], help="cách vẽ box của Florence-2 ở bài A")
    ap.add_argument("--fp32", action="store_true", help="Florence-2 chạy float32 (mặc định float16)")
    ap.add_argument("--debug", type=int, default=0, help="in nguyên văn đầu ra của n mẫu đầu mỗi bài")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "results" / "vlm_spike.json")
    args = ap.parse_args()

    import torch
    from eval2d import DEV, evaluate
    from nuscenes_val import VAL_SCENES
    from PIL import Image

    from src.models.qa_config import load_autolabel_config
    from src.models.schemas import Detection
    from src.services.detectors.base import Detector
    from src.services.nuscenes_data import NuScenesMini

    class Names(Detector):
        def detect(self, image_paths):
            return []

    cfg = load_autolabel_config(ROOT / "configs" / "autolabel.yaml")
    names = Names(cfg)
    names.first_prompt = {name: spec.prompts[0].lower() for name, spec in cfg.classes.items()}
    print("Đọc bảng nuScenes…", flush=True)
    data = NuScenesMini(args.dataroot, args.version)
    attr_name = {t: a["name"] for t, a in data._load("attribute").items()}
    dev, crops = [], []
    for scene, idx, tok in data.keyframes(sorted(VAL_SCENES)):
        f = data.camera_frame(tok, "CAM_FRONT", [], scene, idx)
        path = args.dataroot / f.image.path
        if not path.exists():
            continue
        gt = data.gt_boxes_2d(f, cfg.gt_category_map)
        if scene in DEV:
            dev.append((path, gt))
            continue
        rider = {}
        for ann in data._annotations_of_sample.get(f.sample_token, []):
            an = [attr_name[t] for t in ann["attribute_tokens"]]
            if "cycle.with_rider" in an or "cycle.without_rider" in an:
                rider[ann["instance_token"]] = "cycle.with_rider" in an
        for g in gt:
            if not g["ignore"] and g["bbox"][3] - g["bbox"][1] >= args.min_h and g["bbox"][2] - g["bbox"][0] >= 16:
                crops.append((path, g["bbox"], g["label"], rider.get(g["instance_token"])))
    if args.max_dev:
        dev = dev[: args.max_dev]
    rng = random.Random(0)
    by_cls = defaultdict(list)
    for c in crops:
        by_cls[c[2]].append(c)
    cls_set = [c for k in sorted(by_cls) for c in rng.sample(by_cls[k], min(args.per_class, len(by_cls[k])))]
    cyc = [c for c in crops if c[3] is not None]
    yes, no = [c for c in cyc if c[3]], [c for c in cyc if not c[3]]
    n_r = min(len(yes), len(no), 100)
    rider_set = rng.sample(yes, n_r) + rng.sample(no, n_r)
    print(f"dev {len(dev)} keyframe; B {len(cls_set)} vùng cắt { {k: min(args.per_class, len(v)) for k, v in sorted(by_cls.items())} };"
          f" C {len(rider_set)} xe hai bánh (cân bằng có / không người; tổng có {len(yes)}, không {len(no)})", flush=True)  # fmt: skip

    res = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    cache: dict[Path, Image.Image] = {}

    def img(p: Path):
        if p not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[p] = Image.open(p).convert("RGB")
        return cache[p]

    for mid in args.models:
        print(f"\n===== {mid}", flush=True)
        r = res.setdefault(mid, {})
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            m = Pali(mid) if "paligemma" in mid.lower() else Florence(mid, args.fp32)
            r["load_sec"] = round(time.time() - t0, 1)
            print(f"nạp {r['load_sec']} s, VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)
        except Exception:
            r["error"] = traceback.format_exc()[-1500:]
            print("LỖI nạp model:\n" + r["error"], flush=True)
            continue
        modes = ["detect"] if isinstance(m, Pali) else args.modes
        if "A" not in args.skip:
            for mode in modes:
                try:
                    t0, dets, raw = time.time(), [], Counter()
                    for i, (p, _) in enumerate(dev):
                        out = []
                        for box, phrase in m.detect(img(p), names, mode):
                            raw[phrase.strip().lower()] += 1
                            lb = to_class(names, phrase)
                            if lb:
                                out.append(Detection(bbox=[round(float(v), 1) for v in box], label=lb, score=0.5, models={"vlm": 0.5}))  # fmt: skip
                        dets.append(out)
                        if i < args.debug:
                            print(f"  [debug A {mode}] {m.last[:700]}", flush=True)
                        if i % 20 == 0:
                            print(f"  A {mode} {i}/{len(dev)} {time.time() - t0:.0f}s", flush=True)
                    e = evaluate(dets, [g for _, g in dev], 0.3)
                    e.pop("mAP50")
                    e.pop("ap")
                    e["sec_per_img"] = round((time.time() - t0) / max(len(dev), 1), 2)
                    e["boxes_per_img"] = round(sum(len(d) for d in dets) / max(len(dev), 1), 1)
                    e["raw_top"] = raw.most_common(25)
                    r[f"A_{mode}"] = e
                    print(f"A {mode}: P {e['P']:.3f} R {e['R']:.3f} F1 {e['F1']:.3f}  {e['sec_per_img']} s/ảnh  "
                          f"{e['boxes_per_img']} box/ảnh", flush=True)  # fmt: skip
                except Exception:
                    r[f"A_{mode}"] = {"error": traceback.format_exc()[-1500:]}
                    print("LỖI A:\n" + r[f"A_{mode}"]["error"], flush=True)
        if "B" not in args.skip:
            try:
                t0, ok, tot, conf, raw = time.time(), Counter(), Counter(), Counter(), defaultdict(Counter)
                for i, (p, bbox, label, _) in enumerate(cls_set):
                    crop, box = crop_of(img(p), bbox)
                    text = m.classify(crop, box)
                    if i % max(len(cls_set) // max(args.debug, 1), 1) == 0 and args.debug:
                        print(f"  [debug B {label}] {crop.size} {m.last[:200]!r}", flush=True)
                    pred = to_class(names, text)
                    tot[label] += 1
                    ok[label] += pred == label
                    conf[(label, pred or "none")] += 1
                    raw[label][text.lower()[:40]] += 1
                    if i % 100 == 0:
                        print(f"  B {i}/{len(cls_set)} {time.time() - t0:.0f}s", flush=True)
                r["B_class"] = {
                    "acc": round(sum(ok.values()) / max(sum(tot.values()), 1), 4), "n": sum(tot.values()),
                    "per_class": {k: [ok[k], tot[k]] for k in sorted(tot)},
                    "sec_per_crop": round((time.time() - t0) / max(len(cls_set), 1), 3),
                    "confusion_top": [[a, b, n] for (a, b), n in conf.most_common(60) if a != b][:20],
                    "raw_top": {k: v.most_common(6) for k, v in raw.items()},
                }  # fmt: skip
                print(f"B kiểm lớp: đúng {r['B_class']['acc']:.3f} ({r['B_class']['n']} vùng cắt)  "
                      f"{r['B_class']['sec_per_crop']} s/vùng  {r['B_class']['per_class']}", flush=True)  # fmt: skip
            except Exception:
                r["B_class"] = {"error": traceback.format_exc()[-1500:]}
                print("LỖI B:\n" + r["B_class"]["error"], flush=True)
        if "C" not in args.skip and rider_set:
            try:
                t0, tp, fp, fn, tn, ex = time.time(), 0, 0, 0, 0, []
                for p, bbox, _, has in rider_set:
                    crop, box = crop_of(img(p), bbox)
                    pred, text = m.rider(crop, box)
                    tp += pred and has
                    fp += pred and not has
                    fn += (not pred) and has
                    tn += (not pred) and (not has)
                    if len(ex) < 12:
                        ex.append([bool(has), bool(pred), text[:160]])
                n = tp + fp + fn + tn
                r["C_rider"] = {"acc": round((tp + tn) / max(n, 1), 4), "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                                "sec_per_crop": round((time.time() - t0) / max(n, 1), 3), "examples": ex}  # fmt: skip
                print(f"C có người ngồi: đúng {r['C_rider']['acc']:.3f} (n {n}; tp {tp} fp {fp} fn {fn} tn {tn})  "
                      f"{r['C_rider']['sec_per_crop']} s/vùng", flush=True)  # fmt: skip
            except Exception:
                r["C_rider"] = {"error": traceback.format_exc()[-1500:]}
                print("LỖI C:\n" + r["C_rider"]["error"], flush=True)
        r["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print(f"VRAM đỉnh {r['vram_peak_gb']} GB", flush=True)
        del m
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Ghi", args.out)


if __name__ == "__main__":
    main()
