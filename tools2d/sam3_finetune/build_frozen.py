"""Dựng SAM 3 image model cho train và (tuỳ chọn) đóng băng trunk ViT của vision backbone để vừa 24 GB.
Dùng làm _target_ trong config hydra: build_frozen.build (PYTHONPATH phải có thư mục này)."""
import logging

from sam3.model_builder import build_sam3_image_model


def build(freeze_trunk: bool = True, freeze_language: bool = True, **kw):
    model = build_sam3_image_model(**kw)
    n_all = sum(p.numel() for p in model.parameters())
    frozen = 0
    for name, p in model.named_parameters():
        if (freeze_trunk and name.startswith("backbone.vision_backbone.trunk")) or (
            freeze_language and name.startswith("backbone.language_backbone")
        ):
            p.requires_grad_(False)
            frozen += p.numel()
    logging.getLogger().warning(f"build_frozen: {n_all/1e6:.0f}M tham số, đóng băng {frozen/1e6:.0f}M "
                                f"(trunk={freeze_trunk}, language={freeze_language}); train {(n_all-frozen)/1e6:.0f}M")
    if freeze_trunk:
        # trunk đóng băng: tắt activation checkpointing (checkpoint của torch đòi grad khi recompute -> "Expected grad to
        # be disabled"); không có tham số cần grad nên autograd cũng không giữ activation của trunk
        trunk = model.backbone.vision_backbone.trunk
        for m in [trunk] + list(trunk.modules()):
            if hasattr(m, "use_act_checkpoint"):
                m.use_act_checkpoint = False
        import torch

        trunk.forward = torch.no_grad()(trunk.forward)  # không giữ activation của 800M tham số đóng băng
    return model
