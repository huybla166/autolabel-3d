"""Tách vị trí token của từng prompt trong câu Grounding DINO (src/services/detectors/grounding_dino.py)."""

from __future__ import annotations

from src.services.detectors.grounding_dino import GroundingDinoDetector


class _Tok:
    cls_token, sep_token, pad_token = "[CLS]", "[SEP]", "[PAD]"
    _vocab = ["[CLS]", "car", ".", "pickup", "##truck", ".", "traffic", "cone", ".", "[SEP]"]

    def __call__(self, text):
        return {"input_ids": list(range(len(self._vocab)))}

    def convert_ids_to_tokens(self, ids):
        return [self._vocab[i] for i in ids]


class _Proc:
    tokenizer = _Tok()


def test_token_spans_one_per_prompt():
    d = GroundingDinoDetector.__new__(GroundingDinoDetector)
    d.processor = _Proc()
    d.prompts = ["car", "pickup truck", "traffic cone"]
    d.text = "car . pickup truck . traffic cone ."
    assert d._token_spans() == [[1], [3, 4], [6, 7]]
    d.prompts = ["car", "pickup truck"]
    try:
        d._token_spans()
    except ValueError:
        pass
    else:
        raise AssertionError("phải báo lệch số prompt")
