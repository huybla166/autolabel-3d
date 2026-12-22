"""Đổi checkpoint của bộ train Meta ({"model": state_dict không tiền tố}) sang dạng checkpoint gốc (khoá detector.*)
để nạp lại bằng build_sam3_image_model (train tiếp / dùng với ultralytics). Khoá thiếu (đầu mask) bù từ checkpoint gốc.

    python convert_ckpt.py --ckpt logs_ft1/checkpoints/checkpoint.pt --base weights/sam3.1_multiplex.pt --out weights/sam3.1_ft1.pt
"""
import argparse

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ft = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ft = ft["model"] if "model" in ft else ft
    base = torch.load(a.base, map_location="cpu", weights_only=False)
    base = base["model"] if "model" in base else base
    out = dict(base)
    n = 0
    for k, v in ft.items():
        kk = k if k.startswith("detector.") else "detector." + k
        out[kk] = v
        n += 1
    torch.save({"model": out}, a.out)
    print(f"ghi {a.out}: {n} khoá từ fine-tune, {len(out) - n} khoá giữ từ gốc", flush=True)


if __name__ == "__main__":
    main()
