"""QA cuối bằng VLM (Qwen3-VL) cho keyframe: tìm xe bị đèn pha che và kiểm lớp box đáng ngờ. Chỉ đề xuất, không tự sửa.

Chạy sau QA Agent trong label_keyframe (qa.vlm.enabled, mặc định tắt; Qwen3-VL-8B bf16 cần ~18 GB VRAM):

1. Cờ đèn chói: đốm sáng (xám >= glare_gray, >= glare_min_area px, gần tròn, trong dải chiều cao glare_band) mà tâm không
   nằm trong box nào của detector (score >= glare_cover_score). Hai đốm sát nhau (hai đèn một xe) gộp làm một cờ.
   Mỗi cờ: cắt vùng vuông quanh đốm (crop_scale x cỡ đốm, tối thiểu crop_min_px), hỏi VLM box của phương tiện có đèn đó.
   Box trả về (không trùng box sẵn có, IoU < propose_iou) thành object source "vlm", issue VLM_PROPOSED, rủi ro cao.
2. Kiểm lớp (qa.vlm.classify, mặc định tắt vì trên phan 1 sai nhiều hơn đúng): box của detector score < classify_below hoặc chứa một đốm sáng -> cắt quanh box, hỏi VLM một từ (lớp).
   VLM nói lớp khác -> issue VLM_CLASS_MISMATCH (rủi ro cao), lớp VLM lưu ở object.vlm để người đổi lớp nếu đúng.

Đo trên phan 1 (65 keyframe, 22 xe ngược chiều loá đèn; eval tháng 10/2026, docs dự án): cờ bắt 14/15 xe ngược chiều mà
detector sót, ~1,6 cờ/frame; detector + VLM trên vùng cờ bắt 12/22 xe (detector riêng 7/22), không thêm box thừa,
~0,6 s/frame trên RTX 3090. Chạy thật qua module này (vlm_qa_smoke.py, 10/10/2026): 7/22 -> 13/22, 0 box đề xuất
sai, 1,1 s/frame, 17,8 GB VRAM. Kiểm lớp: trên 22 box xe ngược chiều 8B đúng 21/22, nhưng áp cho mọi box score thấp / dính
đèn thì 24 cờ chỉ 5 đúng, 13 sai -> tắt mặc định.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from src.agents.nodes.risk import score_risk
from src.models.qa_config import AutoLabelConfig, VLMCfg
from src.models.schemas import LabelObject, QAIssue, QAResult, VLMCheck
from src.services.geometry import iou

log = logging.getLogger(__name__)

PROPOSED = "VLM_PROPOSED"
MISMATCH = "VLM_CLASS_MISMATCH"

FIND_PROMPT = (
    "Night dashcam crop. Is there a road user (motorcycle with rider, car, bus, truck, bicycle) whose headlight is the bright "
    "light near the CENTER of this crop? It may be mostly hidden by glare. If yes, output only a JSON list with its box: "
    '[{"bbox_2d": [x1, y1, x2, y2], "label": "motorcycle"}]. If the light is a street lamp, sign or reflection, output [].'
)
CLASSIFY_PROMPT = (
    "Dashcam crop. What road user is at the CENTER of this crop (headlight glare may hide most of it)? "
    "Answer with exactly one word from: motorcycle, car, bus, truck, bicycle, pedestrian, none."
)

# Từ VLM hay dùng -> lớp nội bộ (nuScenes). Thứ tự quan trọng: "motorcycle" trước "bicycle"/"cycle", "bus" trước "car"
_WORDS = [
    ("motorcycle", "motorcycle"), ("motorbike", "motorcycle"), ("scooter", "motorcycle"), ("moped", "motorcycle"),
    ("bicycle", "bicycle"), ("cyclist", "bicycle"), ("bus", "bus"), ("truck", "truck"), ("lorry", "truck"),
    ("trailer", "trailer"), ("pedestrian", "pedestrian"), ("person", "pedestrian"), ("people", "pedestrian"),
    ("rider", "motorcycle"), ("car", "car"), ("van", "car"), ("taxi", "car"), ("suv", "car"), ("bike", "motorcycle"),
]  # fmt: skip


class Asker(Protocol):
    """VLM tối giản: một ảnh RGB + câu hỏi -> câu trả lời. Toạ độ box trong câu trả lời chuẩn hoá 0..1000 (Qwen3-VL)."""

    name: str

    def ask(self, image: np.ndarray, prompt: str, max_new_tokens: int) -> str: ...


class QwenVL:
    """Qwen3-VL qua transformers (>= 4.57). Nạp lười ở lần gọi đầu, dùng chung cho mọi keyframe."""

    def __init__(self, cfg: VLMCfg):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name = cfg.model_id
        self.device = cfg.device
        self.proc = AutoProcessor.from_pretrained(cfg.model_id)
        dtype = getattr(torch, cfg.dtype)
        self.model = AutoModelForImageTextToText.from_pretrained(
            cfg.model_id, dtype=dtype, device_map=cfg.device
        ).eval()
        self._torch = torch

    def ask(self, image: np.ndarray, prompt: str, max_new_tokens: int) -> str:
        from PIL import Image

        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(image)},
                                             {"type": "text", "text": prompt}]}]  # fmt: skip
        inputs = self.proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        with self._torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]


_lock = threading.Lock()
_cache: dict[tuple, Asker] = {}


def get_asker(cfg: VLMCfg) -> Asker:
    """Một VLM cho mỗi (model, device, dtype) trong cả tiến trình: nạp 8B mất ~1 phút và ~17 GB VRAM."""
    key = (cfg.model_id, cfg.device, cfg.dtype)
    with _lock:
        if key not in _cache:
            log.info("Nạp VLM %s lên %s", cfg.model_id, cfg.device)
            _cache[key] = QwenVL(cfg)
        return _cache[key]


# ---------------------------------------------------------------- ảnh


def bright_blobs(gray: np.ndarray, cfg: VLMCfg) -> list[list[int]]:
    """Đốm sáng gần tròn trong dải chiều cao glare_band: [x1, y1, x2, y2] theo pixel ảnh."""
    import cv2

    h = gray.shape[0]
    y0, y1 = int(cfg.glare_band[0] * h), int(cfg.glare_band[1] * h)
    n, _, st, _ = cv2.connectedComponentsWithStats((gray[y0:y1] >= cfg.glare_gray).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, a = (int(v) for v in st[i])
        if a >= cfg.glare_min_area and 0.3 <= bw / max(bh, 1) <= 3 and a / (bw * bh) >= 0.4:
            out.append([x, y + y0, x + bw, y + y0 + bh])
    return out


def _center(b) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside(p: tuple[float, float], b) -> bool:
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def glare_flags(blobs: list[list[int]], boxes: list[list[float]], cfg: VLMCfg) -> list[list[int]]:
    """Đốm sáng không nằm trong box nào (boxes = box detector đủ tin cậy), gộp các đốm sát nhau (hai đèn một xe)."""
    free = [b for b in blobs if not any(_inside(_center(b), d) for d in boxes)]
    merged: list[list[int]] = []
    for b in sorted(free, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        cx, cy = _center(b)
        if not any(abs(cx - _center(m)[0]) < cfg.glare_merge_px[0] and abs(cy - _center(m)[1]) < cfg.glare_merge_px[1]
                   for m in merged):  # fmt: skip
            merged.append(b)
    return merged


def square_crop(img: np.ndarray, center: tuple[float, float], side: float, out_px: int) -> tuple[np.ndarray, list[int]]:
    """Vùng vuông cạnh `side` quanh `center` (cắt theo biên ảnh), phóng / thu cạnh dài về out_px. Trả về (ảnh, vùng gốc)."""
    import cv2

    h, w = img.shape[:2]
    x1, y1 = int(max(0, center[0] - side / 2)), int(max(0, center[1] - side / 2))
    x2, y2 = int(min(w, center[0] + side / 2)), int(min(h, center[1] + side / 2))
    c = img[y1:y2, x1:x2]
    if c.size and out_px:
        f = out_px / max(c.shape[:2])
        c = cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    return c, [x1, y1, x2, y2]


# ---------------------------------------------------------------- đọc câu trả lời


def to_class(word: str, classes: set[str]) -> str | None:
    """Từ / cụm từ của VLM -> lớp nội bộ có trong taxonomy; None nếu "none" hoặc không nhận ra."""
    w = word.lower().strip().strip(".\"' ")
    if not w or w.startswith("none") or w.startswith("no "):
        return None
    if w.replace(" ", "_") in classes:
        return w.replace(" ", "_")
    for k, c in _WORDS:
        if re.search(rf"\b{k}", w) and c in classes:
            return c
    return None


def parse_boxes(text: str, region: list[int], classes: set[str]) -> list[tuple[list[float], str]]:
    """JSON [{"bbox_2d": [..], "label": ..}] (toạ độ 0..1000 trong vùng cắt) -> box pixel ảnh gốc + lớp nội bộ."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        items = []
        for x in re.findall(r"\{[^{}]*\}", m.group(0)):
            try:
                items.append(json.loads(x))
            except json.JSONDecodeError:
                continue
    rx1, ry1, rx2, ry2 = region
    sx, sy = (rx2 - rx1) / 1000, (ry2 - ry1) / 1000
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        b = it.get("bbox_2d") or it.get("bbox")
        lab = to_class(str(it.get("label", "")), classes)
        if not isinstance(b, list) or len(b) != 4 or lab is None:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in b)
        except (TypeError, ValueError):
            continue
        box = [round(rx1 + x1 * sx, 1), round(ry1 + y1 * sy, 1), round(rx1 + x2 * sx, 1), round(ry1 + y2 * sy, 1)]
        if box[2] > box[0] and box[3] > box[1]:
            out.append((box, lab))
    return out


def drop_repeats(props: list[tuple[list[float], str]], min_h: float) -> list[tuple[list[float], str]]:
    """Bỏ box quá thấp, lỗi lặp khi sinh (>= 4 box cùng lớp, cùng hàng, cùng cỡ) và box gần trùng nhau."""
    props = [p for p in props if p[0][3] - p[0][1] >= min_h]

    def row(p):
        b, lab = p
        h = b[3] - b[1]
        return [q for q in props if q[1] == lab and abs(q[0][1] - b[1]) < 6 and abs((q[0][3] - q[0][1]) - h) <= 0.1 * h + 2]

    props = [p for p in props if len(row(p)) < 4]
    out: list[tuple[list[float], str]] = []
    for p in props:
        if not any(iou(p[0], q[0]) > 0.7 for q in out):
            out.append(p)
    return out


# ---------------------------------------------------------------- bước QA


def _with_issue(qa: QAResult | None, issue: QAIssue, config: AutoLabelConfig) -> QAResult:
    """Thêm issue VLM (không trùng) và đẩy rủi ro lên mức cao: không bao giờ vào nhóm duyệt theo lô."""
    qa = qa or QAResult(risk=0.0, level="low")
    issues = [i for i in qa.issues if i.code != issue.code] + [issue]
    scored = score_risk(qa.model_copy(update={"issues": issues}), config.qa.risk)
    risk = round(max(scored.risk, config.qa.risk.levels.high), 3)
    return scored.model_copy(update={"risk": risk, "level": "high"})


def mismatch_issue(obj: LabelObject) -> QAIssue | None:
    v = obj.vlm
    if v is None or v.kind != "classified" or v.label is None or v.label == obj.label:
        return None
    return QAIssue(code=MISMATCH, group="vlm", message=f"VLM ({v.model}) thấy {v.label}, detector gán {obj.label}")


def reapply(obj: LabelObject, config: AutoLabelConfig) -> None:
    """Gắn lại issue VLM sau khi QA được tính lại (sweep_review.requalify_frame) — kết quả VLM lưu ở obj.vlm."""
    issue = mismatch_issue(obj)
    if issue is not None:
        obj.qa = _with_issue(obj.qa, issue, config)


def review_frame(
    image_bgr: np.ndarray,
    objects: list[LabelObject],
    config: AutoLabelConfig,
    asker: Asker,
) -> list[LabelObject]:
    """Chạy bước VLM cho một keyframe: trả về danh sách object mới (object cũ kèm kết quả kiểm lớp + đề xuất VLM)."""
    import cv2

    cfg = config.qa.vlm
    classes = set(config.classes) or {"car", "truck", "bus", "motorcycle", "bicycle", "pedestrian"}
    check = set(cfg.classify_labels) & classes
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    blobs = bright_blobs(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), cfg)
    budget = cfg.max_calls_per_frame
    out = [o.model_copy(deep=True) for o in objects]

    # 1. Cờ đèn chói -> đề xuất box
    cover = [o.bbox for o in out if o.score >= cfg.glare_cover_score]
    proposals: list[tuple[list[float], str, list[int], str]] = []
    for flag in glare_flags(blobs, cover, cfg):
        if budget <= 0:
            break
        budget -= 1
        side = max(cfg.crop_min_px, cfg.crop_scale * max(flag[2] - flag[0], flag[3] - flag[1]))
        crop, region = square_crop(rgb, _center(flag), side, cfg.crop_px)
        if not crop.size:
            continue
        text = asker.ask(crop, FIND_PROMPT, cfg.find_max_new_tokens)
        for box, lab in parse_boxes(text, region, classes):
            box = [max(0.0, box[0]), max(0.0, box[1]), min(float(w), box[2]), min(float(h), box[3])]
            proposals.append((box, lab, flag, text.strip()[:200]))

    taken = [o.review.final_bbox or o.bbox for o in out if o.review.status != "deleted"]
    kept = drop_repeats([(b, lab) for b, lab, _, _ in proposals], cfg.min_box_px)
    used = {o.object_id for o in out}
    n = 0
    for box, lab, flag, text in proposals:
        if (box, lab) not in kept or any(iou(box, t) >= cfg.propose_iou for t in taken):
            continue
        n += 1
        while f"v{n}" in used:
            n += 1
        issue = QAIssue(code=PROPOSED, group="vlm",
                        message=f"Đèn chói không có box; VLM ({asker.name}) thấy {lab} ở đây — xác nhận hoặc xoá")  # fmt: skip
        qa = _with_issue(QAResult(risk=0.0, level="low", terms={"detection": 1.0 - cfg.proposal_score}), issue, config)
        out.append(LabelObject(object_id=f"v{n}", bbox=box, label=lab, score=cfg.proposal_score, source="vlm", qa=qa,
                               vlm=VLMCheck(model=asker.name, kind="proposed", label=lab,
                                            glare=[float(v) for v in flag], answer=text)))  # fmt: skip
        used.add(f"v{n}")
        taken.append(box)

    # 2. Kiểm lớp box đáng ngờ: score thấp hoặc chứa đốm sáng; ưu tiên score thấp nhất
    def suspicious(o: LabelObject) -> bool:
        if not cfg.classify or o.source != "model" or o.label not in check or o.review.status == "deleted":
            return False
        return o.score < cfg.classify_below or (cfg.classify_glare and any(_inside(_center(b), o.bbox) for b in blobs))

    for o in sorted((o for o in out if suspicious(o)), key=lambda o: o.score):
        if budget <= 0:
            break
        budget -= 1
        bw, bh = o.bbox[2] - o.bbox[0], o.bbox[3] - o.bbox[1]
        side = max(bw, bh, cfg.classify_min_px) * (1 + cfg.classify_pad)
        crop, _ = square_crop(rgb, _center(o.bbox), side, 0)
        if not crop.size:
            continue
        if max(crop.shape[:2]) < cfg.classify_px:
            crop, _ = square_crop(rgb, _center(o.bbox), side, cfg.classify_px)
        text = asker.ask(crop, CLASSIFY_PROMPT, 8)
        o.vlm = VLMCheck(model=asker.name, kind="classified", label=to_class(text, classes), answer=text.strip()[:60])
        reapply(o, config)

    return out


def frame_risk(objects: list[LabelObject]) -> float:
    return max((o.qa.risk for o in objects if o.qa and o.source in ("model", "track", "vlm")), default=0.0)


def run_on_keyframe(
    objects: list[LabelObject],
    image_path: Path,
    config: AutoLabelConfig,
    asker_factory: Callable[[VLMCfg], Asker] | None = None,
) -> list[LabelObject]:
    """Gọi từ pipeline.label_keyframe. Lỗi VLM (thiếu thư viện, hết VRAM...) không làm hỏng việc gán nhãn: ghi log, giữ
    nguyên object."""
    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        log.warning("VLM QA: không đọc được %s", image_path)
        return objects
    try:
        return review_frame(img, objects, config, (asker_factory or get_asker)(config.qa.vlm))
    except Exception:  # noqa: BLE001 — bước phụ, không được chặn gán nhãn
        log.exception("VLM QA lỗi ở %s, bỏ qua bước VLM cho frame này", image_path)
        return objects
