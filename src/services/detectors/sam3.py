"""SAM 3 / 3.1 (Meta, chạy qua Ultralytics `SAM3SemanticPredictor`): phát hiện theo prompt chữ, trả box + mask.

Chọn trong Cài đặt → "Mô hình phát hiện 2D" → SAM 3.1 (`detection.yoloe.weights` trỏ tới file `sam3*.pt`; build_detector
chuyển sang lớp này). Open-vocab: nhận mọi lớp trong config, kể cả lớp người dùng thêm. Trên 1.000 ảnh nuImages val
zero-shot mAP50 0.48 (v2 0.79) nhưng ở miền v2 chưa thấy thì hơn hẳn (BDD đêm 0.52 so với 0.35, eval/report mục 3g);
~1 s / ảnh và ~8 GB VRAM trên RTX 3090 (v2 0.04 s). Trọng số gated trên Hugging Face (facebook/sam3.1, phải xin quyền),
đặt ở weights/sam3.1_multiplex.pt của máy chạy worker.

Điểm của SAM 3.1 lệch lên so với v2 (ngưỡng F1 tốt nhất 0.57 so với 0.29): điểm trả về = (điểm gốc − score_offset) /
(1 − score_offset) để các ngưỡng của sản phẩm (giữ box, gợi ý, QA) dùng chung được.
"""

from __future__ import annotations

from pathlib import Path

from src.models.qa_config import AutoLabelConfig
from src.models.schemas import Detection
from src.services.detectors.base import Detector, pick_device
from src.services.detectors.fusion import fuse_detections


def is_sam3_weights(weights: str) -> bool:
    return Path(str(weights)).name.lower().startswith("sam3")


def calibrate(score: float, offset: float) -> float:
    """Điểm gốc của SAM 3.1 -> thang điểm của v2 (0 nếu dưới offset)."""
    if offset <= 0:
        return round(float(score), 4)
    return round(max(0.0, (float(score) - offset) / (1.0 - offset)), 4)


class Sam3Detector(Detector):
    name = "sam3"

    def __init__(self, config: AutoLabelConfig, weights: str | None = None):
        super().__init__(config)
        self.cfg = config.detection.sam3
        self.weights = str(weights or self.cfg.weights)
        if not Path(self.weights).is_file():
            raise FileNotFoundError(
                f"Không thấy trọng số SAM 3.1: {self.weights}. Trọng số gated trên Hugging Face (facebook/sam3.1): xin quyền, "
                "tải sam3.1_multiplex.pt về thư mục weights/ của máy chạy worker, hoặc chọn lại mô hình v2 trong Cài đặt."
            )
        from ultralytics.models.sam import SAM3SemanticPredictor

        self.device = pick_device()
        # Ngưỡng gốc tương ứng với detection.score_threshold sau khi quy đổi điểm
        off = self.cfg.score_offset
        raw_conf = off + config.detection.score_threshold * (1 - off) if off > 0 else config.detection.score_threshold
        self.raw_conf = max(0.01, raw_conf)
        self.pred = SAM3SemanticPredictor(
            overrides={
                "conf": self.raw_conf, "task": "segment", "mode": "predict", "model": self.weights, "imgsz": self.cfg.imgsz,
                "device": self.device, "half": self.device == "cuda", "verbose": False, "save": False,
            }
        )  # fmt: skip

    @property
    def version(self) -> str:
        return f"{self.name}-{Path(self.weights).stem}-{self.cfg.imgsz}-o{self.cfg.score_offset}"

    def _detect_one(self, path: Path) -> list[Detection]:
        from src.services.detectors.yoloe import simplify_polygon

        self.pred.set_image(str(path))
        dets: list[Detection] = []
        chunk = max(1, self.cfg.chunk)
        for s in range(0, len(self.prompts), chunk):
            part = self.prompts[s : s + chunk]
            res = self.pred(text=part)
            for r in res if isinstance(res, list) else [res]:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                masks = getattr(r, "masks", None) if self.cfg.masks else None
                polys = masks.xy if masks is not None and len(masks.xy) == len(r.boxes) else [None] * len(r.boxes)
                for box, sc, k, poly in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), polys, strict=True):
                    ph = part[int(k)] if 0 <= int(k) < len(part) else part[0]
                    score = calibrate(sc, self.cfg.score_offset)
                    if score <= 0:
                        continue
                    dets.append(
                        Detection(
                            mask=simplify_polygon(poly),
                            bbox=[round(v, 1) for v in box],
                            label=self.prompt_to_class[ph],
                            score=score,
                            models={"sam3": score},
                        )
                    )
        # Nhiều cụm từ của cùng lớp ("car", "van", "suv") cho box trùng: gộp như bước gộp của ensemble
        return fuse_detections({"sam3": dets}, self.config.detection.fusion_iou)

    def detect(self, image_paths: list[Path]) -> list[list[Detection]]:
        return [self._detect_one(Path(p)) for p in image_paths]
