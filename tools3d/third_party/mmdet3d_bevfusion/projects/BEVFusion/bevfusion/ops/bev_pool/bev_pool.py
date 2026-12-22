# Bản vá (P-130): bev_pool thuần PyTorch thay cho bev_pool_ext (CUDA). Cùng cách đánh chỉ số với
# src/bev_pool_cuda.cu: out[b, z, x, y, c] = tổng feats của các điểm rơi vào ô đó; chỉ dùng để suy luận.
import torch


def bev_pool(feats, coords, B, D, H, W):
    assert feats.shape[0] == coords.shape[0]
    coords = coords.long()
    idx = ((coords[:, 3] * D + coords[:, 2]) * H + coords[:, 0]) * W + coords[:, 1]
    out = feats.new_zeros((B * D * H * W, feats.shape[1]))
    out.index_add_(0, idx, feats)
    return out.view(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
