# Bản vá của P-130 (xem ../../../../README.md): chạy trên Windows không cần biên dịch op CUDA:
# - voxelization dùng op có sẵn trong mmcv; op của mmcv trả toạ độ voxel theo (z, y, x) còn op gốc của BEVFusion trả
#   (x, y, z) (sparse_shape trong config là [1440, 1440, 41]) -> đảo lại cột toạ độ;
# - bev_pool viết lại thuần PyTorch (index_add_), chỉ dùng cho suy luận.
from mmcv.ops import DynamicScatter, dynamic_scatter, voxelization
from mmcv.ops import Voxelization as _MMCVVoxelization

from .bev_pool import bev_pool


class Voxelization(_MMCVVoxelization):

    def forward(self, input):
        out = super().forward(input)
        if isinstance(out, tuple):  # hard voxelize: (voxels, coors, num_points)
            voxels, coors, num = out
            return voxels, coors[:, [2, 1, 0]].contiguous(), num
        return out[:, [2, 1, 0]].contiguous()  # dynamic voxelize: coors


__all__ = [
    'bev_pool', 'Voxelization', 'voxelization', 'dynamic_scatter',
    'DynamicScatter'
]
