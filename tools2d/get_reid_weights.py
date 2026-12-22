"""Tải trọng số ReID OSNet (torchreid, huấn luyện trên MSMT17) từ Google Drive về weights/ cho BoT-SORT
(propagation.botsort_reid = osnet). Cần `pip install gdown`.

    python tools2d/get_reid_weights.py [--variant osnet_x1_0] [--out weights]

Nguồn: model zoo của torchreid (https://github.com/KaiyangZhou/deep-person-reid, MIT); id file lấy từ bảng
TRAINED_URLS của BoxMOT. Kiểm tra sau khi tải: nạp được bằng src.services.reid_osnet.load_osnet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

URLS = {
    "osnet_x1_0_msmt17.pt": "https://drive.google.com/uc?id=112EMUfBPYeYg70w-syK6V6Mx8-Qb9Q1M",
    "osnet_x0_75_msmt17.pt": "https://drive.google.com/uc?id=1QEGO6WnJ-BmUzVPd3q9NoaO_GsPNlmWc",
    "osnet_x0_5_msmt17.pt": "https://drive.google.com/uc?id=1UT3AxIaDvS2PdxzZmbkLmjtiqq7AIKCv",
    "osnet_x0_25_msmt17.pt": "https://drive.google.com/uc?id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="osnet_x1_0", choices=[k.rsplit("_msmt17", 1)[0] for k in URLS])
    ap.add_argument("--out", default=str(ROOT / "weights"))
    args = ap.parse_args()
    name = f"{args.variant}_msmt17.pt"
    dst = Path(args.out) / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file():
        import gdown

        gdown.download(URLS[name], str(dst), quiet=False)
    import numpy as np

    from src.services.reid_osnet import OsnetEmbedder

    emb = OsnetEmbedder(dst, device="cpu")
    f = emb.embed([np.full((64, 32, 3), 128, np.uint8)])[0]
    print(f"{dst}: {dst.stat().st_size / 1e6:.1f} MB, đặc trưng {f.shape[0]} chiều, chuẩn {np.linalg.norm(f):.3f}")


if __name__ == "__main__":
    main()
