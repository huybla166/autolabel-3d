"""Grounding DINO (HuggingFace transformers): open-vocab theo câu mô tả.

Bản 1.5 Edge chỉ có qua API; ở đây dùng bản open-weight grounding-dino-tiny/base.
Lớp của mỗi box lấy thẳng từ logit theo token: điểm của prompt = max logit trên các token của prompt đó, lớp = prompt
có điểm cao nhất (như cách chấm của Grounding DINO gốc). Không dùng post_process_grounded_object_detection: cách ghép
cụm từ theo text_threshold của transformers đổi giữa các bản (số nhãn lệch số box ở bản 5.x) và ở ngưỡng thấp hay ghép
nhiều prompt thành một cụm.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.models.qa_config import AutoLabelConfig
from src.models.schemas import Detection
from src.services.detectors.base import Detector, pick_device


class GroundingDinoDetector(Detector):
    name = "grounding_dino"

    def __init__(self, config: AutoLabelConfig):
        super().__init__(config)
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.cfg = config.detection.grounding_dino
        self.device = pick_device()
        self.processor = AutoProcessor.from_pretrained(self.cfg.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.cfg.model_id).to(self.device).eval()
        self.text = " . ".join(self.prompts) + " ."
        self.spans = self._token_spans()

    def _token_spans(self) -> list[list[int]]:
        """Vị trí token của từng prompt trong câu "a . b . c ." (bỏ [CLS] / [SEP], tách theo dấu chấm)."""
        tok = self.processor.tokenizer
        tokens = tok.convert_ids_to_tokens(tok(self.text)["input_ids"])
        spans: list[list[int]] = []
        cur: list[int] = []
        for i, t in enumerate(tokens):
            if t in (tok.cls_token, tok.sep_token, tok.pad_token):
                continue
            if t == ".":
                if cur:
                    spans.append(cur)
                cur = []
            else:
                cur.append(i)
        if cur:
            spans.append(cur)
        if len(spans) != len(self.prompts):
            raise ValueError(f"tách prompt được {len(spans)} cụm, có {len(self.prompts)} prompt: {self.text}")
        return spans

    @property
    def version(self) -> str:
        return f"{self.name}-{self.cfg.model_id.split('/')[-1]}"

    def detect(self, image_paths: list[Path]) -> list[list[Detection]]:
        thr = max(self.cfg.box_threshold, self.config.detection.score_threshold)
        out = []
        for path in image_paths:
            image = Image.open(path).convert("RGB")
            w, h = image.size
            inputs = self.processor(images=image, text=self.text, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                outputs = self.model(**inputs)
            probs = outputs.logits[0].sigmoid()  # (số query, số token)
            per_prompt = self.torch.stack([probs[:, span].max(dim=1).values for span in self.spans], dim=1)
            scores, idx = per_prompt.max(dim=1)
            keep = (scores >= thr).nonzero(as_tuple=True)[0]
            dets = []
            for q in keep.tolist():
                cx, cy, bw, bh = outputs.pred_boxes[0][q].tolist()
                box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                label = self.prompt_to_class[self.prompts[int(idx[q])]]
                score = round(float(scores[q]), 4)
                dets.append(
                    Detection(bbox=[round(v, 1) for v in box], label=label, score=score, models={self.name: score})
                )
            out.append(dets)
        return out
