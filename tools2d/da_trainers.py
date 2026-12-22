"""Bản tối giản của các cách domain adaptation cần chen vào vòng train của Ultralytics (dùng trong da_more.py).

A6 Mean Teacher (kiểu Unbiased / Adaptive Teacher, cập nhật theo epoch): thầy = EMA của trò (last.pt Ultralytics ghi mỗi
    epoch). Đầu mỗi epoch (từ epoch 2), thầy dự đoán lại trên ảnh miền đích CHƯA tăng cường (nhìn "nhẹ"), giữ box điểm
    >= conf làm nhãn giả mới; trò học các ảnh đó qua mosaic + STRONG_AUG (nhìn "mạnh"). Epoch 1 dùng nhãn giả của bản
    full (như g2). Bản đầy đủ cập nhật nhãn từng batch với hai nhánh tăng cường của cùng ảnh: phải viết lại dataloader
    của Ultralytics, không làm.
A7 DANN tối giản: bộ phân miền (nguồn nuImages / đích nhãn giả) trên đặc trưng neck (3 mức, pooling toàn ảnh), qua lớp
    đảo gradient; loss_tổng = loss_detection + lam(t) * batch * BCE, lam tăng dần theo 2/(1+exp(-10p))-1.
A8 Test-time adaptation trên ảnh miền đích không nhãn: AdaBN (thay thống kê BatchNorm bằng thống kê miền đích) và TENT
    (AdaBN + tối ưu entropy dự đoán chỉ trên gamma / beta của BatchNorm).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn


# ---------------------------------------------------------------- A6 Mean Teacher
def mean_teacher_trainer(targets: list[str], run_dir: Path, conf: float = 0.5, imgsz: int = 1280):
    from self_train import finetune_trainer

    base = finetune_trainer()
    key = {_norm(t) for t in targets}

    class Trainer(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.add_callback("on_train_epoch_start", _refresh)

    def _refresh(tr):
        if tr.epoch == 0:
            return
        last = Path(tr.wdir) / "last.pt"
        if not last.exists():
            return
        import json
        import time

        from ultralytics import YOLOE

        t0 = time.time()
        ds = tr.train_loader.dataset
        idx = [i for i, f in enumerate(ds.im_files) if _norm(f) in key]
        teacher = YOLOE(str(last))
        lst = Path(run_dir) / "mt_targets.txt"
        lst.write_text("\n".join(ds.im_files[i] for i in idx), encoding="utf-8")
        new = {}
        for r in teacher.predict(str(lst), imgsz=imgsz, conf=conf, batch=8, device=tr.device, half=tr.device.type != "cpu",
                                 verbose=False, stream=True):  # fmt: skip
            b = r.boxes
            new[_norm(r.path)] = (b.cls.cpu().numpy().reshape(-1, 1).astype("float32"), b.xywhn.cpu().numpy().astype("float32"))
        del teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        changed = boxes = 0
        for i in idx:
            got = new.get(_norm(ds.im_files[i]))
            if got is None:
                continue
            cls, xywh = got
            lb = ds.labels[i]
            changed += int(len(cls) != len(lb["cls"]))
            lb["cls"], lb["bboxes"] = cls, xywh
            lb["segments"] = []
            boxes += len(cls)
        tr.train_loader.reset()  # tiến trình con của dataloader nạp lại nhãn mới
        log = Path(run_dir) / "mt_log.jsonl"
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": tr.epoch, "images": len(idx), "boxes": boxes, "n_changed": changed,
                                "sec": round(time.time() - t0, 1)}) + "\n")  # fmt: skip

    return Trainer


def _norm(p: str) -> str:
    return str(p).replace("\\", "/").lower()


# ---------------------------------------------------------------- A7 DANN
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DomainHead(nn.Module):
    def __init__(self, chans: list[int]):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(sum(chans), 256), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        x = torch.cat([f.float().mean(dim=(2, 3)) for f in feats], dim=1)
        return self.mlp(_GradReverse.apply(x, 1.0)).squeeze(1)


class _DannCriterion:
    """Bọc criterion của mô hình: cộng loss phân miền vào loss detection (chỉ trên mô hình đang train, không lưu)."""

    def __init__(self, inner, owner):
        self.inner, self.owner = inner, owner

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def __call__(self, preds, batch):
        loss, items = self.inner(preds, batch)
        o = self.owner
        feats = o.feats
        if not feats or o.head is None:
            return loss, items
        dom = torch.tensor([1.0 if o.is_target(f) else 0.0 for f in batch["im_file"]], device=feats[0].device)
        logit = o.head(feats)
        dl = nn.functional.binary_cross_entropy_with_logits(logit.float(), dom)
        lam = o.lam_now()
        bs = len(batch["im_file"])
        o.feats = None
        if isinstance(items, dict):
            items = {**items, "dann": dl.detach()}
        return loss.sum() + lam * bs * dl, items


def dann_trainer(is_target, lam: float = 0.1):
    from self_train import finetune_trainer

    base = finetune_trainer()

    class Trainer(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.head, self.feats, self.is_target = None, None, is_target
            self.add_callback("on_pretrain_routine_end", _attach)

        def lam_now(self) -> float:
            p = (self.epoch + 0.5) / max(1, self.epochs)
            return lam * (2 / (1 + math.exp(-10 * p)) - 1)

    def _attach(tr):
        from ultralytics.utils.torch_utils import unwrap_model

        model = unwrap_model(tr.model)
        head = model.model[-1]

        def hook(_m, args):
            x = args[0]
            if model.training and isinstance(x, (list, tuple)):
                tr.feats = [t for t in x if t.dim() == 4]  # bỏ phần tử cuối (text embedding của lớp)

        head.register_forward_pre_hook(hook)  # chỉ mô hình đang train; bản EMA (bản được lưu) đã sao từ trước
        dev = next(model.parameters()).device
        chans = _neck_channels(model, dev, tr.args.imgsz)
        tr.head = DomainHead(chans).to(dev)
        g0 = tr.optimizer.param_groups[0]
        tr.optimizer.add_param_group({"params": list(tr.head.parameters()), "lr": g0["lr"], "initial_lr": g0.get("initial_lr", g0["lr"]),
                                      "weight_decay": 0.0, "param_group": "dann"})  # fmt: skip
        sch = tr.scheduler  # LambdaLR: thêm lịch lr cho nhóm tham số mới (cùng lịch nhóm 0)
        sch.base_lrs.append(g0.get("initial_lr", g0["lr"]))
        sch.lr_lambdas.append(sch.lr_lambdas[0])
        if hasattr(sch, "_last_lr"):
            sch._last_lr = list(sch._last_lr) + [g0["lr"]]
        if getattr(model, "criterion", None) is None:
            model.criterion = model.init_criterion()
        model.criterion = _DannCriterion(model.criterion, tr)

    return Trainer


def _neck_channels(model, dev, imgsz) -> list[int]:
    got = {}
    head = model.model[-1]
    h = head.register_forward_pre_hook(lambda _m, args: got.setdefault("x", args[0]))
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 64, 64, device=dev))
    model.train(was)
    h.remove()
    return [int(t.shape[1]) for t in got["x"] if t.dim() == 4]


# ---------------------------------------------------------------- A8 AdaBN / TENT
def _batches(imgs: list[str], imgsz: int, bs: int, dev):
    import cv2
    import numpy as np
    from ultralytics.data.augment import LetterBox

    lb = LetterBox((imgsz, imgsz), auto=False, stride=32)
    for i in range(0, len(imgs), bs):
        arr = []
        for f in imgs[i : i + bs]:
            im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            arr.append(lb(image=im)[..., ::-1].transpose(2, 0, 1))
        if arr:
            yield torch.from_numpy(np.ascontiguousarray(np.stack(arr))).to(dev).float() / 255


def _load(weights: str, device: str):
    from ultralytics import YOLOE

    m = YOLOE(weights)
    dev = torch.device("cpu" if device == "cpu" else f"cuda:{device}" if str(device).isdigit() else device)
    net = m.model.to(dev).float()
    for p_ in net.parameters():
        p_.requires_grad_(False)
    bns = [x for x in net.modules() if isinstance(x, nn.BatchNorm2d)]
    return m, net, bns, dev


def _save(m, net, out: str) -> None:
    net.eval()
    m.save(out)


def adabn(weights: str, imgs: list[str], out: str, device: str = "0", imgsz: int = 1280, bs: int = 8) -> None:
    m, net, bns, dev = _load(weights, device)
    net.eval()
    for b in bns:
        b.reset_running_stats()
        b.momentum = None  # trung bình cộng dồn trên cả dòng ảnh đích
        b.train()
    with torch.no_grad():
        for x in _batches(imgs, imgsz, bs, dev):
            net(x)
    _save(m, net, out)


def tent(weights: str, imgs: list[str], out: str, device: str = "0", imgsz: int = 1280, bs: int = 4, lr: float = 1e-4) -> None:
    """Entropy nhị phân của điểm từng lớp trên các anchor tự tin nhất (top 100 / ảnh), chỉ cập nhật gamma / beta."""
    m, net, bns, dev = _load(weights, device)
    net.eval()
    params = []
    for b in bns:
        b.reset_running_stats()
        b.momentum = None
        b.train()
        b.weight.requires_grad_(True)
        b.bias.requires_grad_(True)
        params += [b.weight, b.bias]
    opt = torch.optim.Adam(params, lr=lr)
    for x in _batches(imgs, imgsz, bs, dev):
        y = net(x)
        y = y[0] if isinstance(y, (list, tuple)) else y
        cls = y[:, 4:, :].clamp(1e-6, 1 - 1e-6)  # (B, nc, N): điểm sau sigmoid
        top = cls.max(1).values.topk(min(100, cls.shape[2]), dim=1).indices
        sel = torch.gather(cls, 2, top.unsqueeze(1).expand(-1, cls.shape[1], -1))
        ent = -(sel * sel.log() + (1 - sel) * (1 - sel).log()).sum(1).mean()
        opt.zero_grad()
        ent.backward()
        opt.step()
    for p_ in params:
        p_.requires_grad_(False)
    _save(m, net, out)
