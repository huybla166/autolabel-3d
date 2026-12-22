"""Vá nhỏ cho sam3 repo chạy trên Windows không có triton (chỉ ảnh hưởng tracker video và kernel focal loss; focal loss
dùng bản PyTorch thuần có sẵn trong loss_fns)."""
import sys
from pathlib import Path

repo = Path(sys.argv[1])
patches = [
    (repo / "sam3" / "train" / "trainer.py",
     "        self.model = nn.parallel.DistributedDataParallel(\n",
     "        if dist.get_world_size() == 1:  # 1 GPU tren Windows: DDP (gloo) all_reduce grad CUDA bi access violation -> khong boc\n"
     "            self.model.no_sync = contextlib.nullcontext\n            return\n"
     "        self.model = nn.parallel.DistributedDataParallel(\n"),
    (repo / "sam3" / "train" / "loss" / "sam3_loss.py",
     "            torch.distributed.all_reduce(num_boxes)\n",
     "            if get_world_size() > 1:  # gloo tren Windows khong all_reduce duoc tensor CUDA; 1 GPU thi khong can\n                torch.distributed.all_reduce(num_boxes)\n"),
    (repo / "sam3" / "model" / "vitdet.py",
     "    def forward(self, x):\n        x = addmm_act(type(self.act), self.fc1, x)\n",
     "    def forward(self, x):\n        if torch.is_grad_enabled():  # train: op fused chi chay khi khong co grad\n            x = self.act(self.fc1(x))\n        else:\n            x = addmm_act(type(self.act), self.fc1, x)\n"),
    (repo / "sam3" / "model" / "sam3_tracker_utils.py",
     "from sam3.model.edt import edt_triton\n",
     "try:\n    from sam3.model.edt import edt_triton\nexcept ImportError:  # Windows khong co triton: chi anh huong tracker video\n    edt_triton = None\n"),
    (repo / "sam3" / "train" / "loss" / "loss_fns.py",
     "from sam3.train.loss.sigmoid_focal_loss import (\n    triton_sigmoid_focal_loss,\n    triton_sigmoid_focal_loss_reduce,\n)\n",
     "try:\n    from sam3.train.loss.sigmoid_focal_loss import (\n        triton_sigmoid_focal_loss,\n        triton_sigmoid_focal_loss_reduce,\n    )\n\n    _HAS_TRITON = True\nexcept ImportError:  # Windows khong co triton: dung focal loss PyTorch thuan\n    _HAS_TRITON = False\n"),
    (repo / "sam3" / "train" / "loss" / "loss_fns.py",
     "    if not (0 <= alpha <= 1) and triton:\n",
     "    triton = triton and _HAS_TRITON\n    if not (0 <= alpha <= 1) and triton:\n"),
]
for p, old, new in patches:
    s = p.read_text(encoding="utf-8")
    if new in s:
        print("đã vá:", p.name)
    elif old in s:
        p.write_text(s.replace(old, new, 1), encoding="utf-8")
        print("vá:", p.name)
    else:
        raise SystemExit(f"không thấy đoạn cần vá trong {p}")
