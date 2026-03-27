"""
点云脱敏处理器（预留接口）
==========================
当前版本仅提供接口定义和架构骨架，实际检测逻辑待后续实现。

两种实现路线：
  A. 投影法（推荐，精度高）：
     需要相机内参 + LiDAR→Camera 外参：
     1. 将点云投影到图像平面
     2. 对图像运行 ImageDesensitizer 获取敏感区域 mask
     3. 反投影 mask 区域，过滤对应的 3D 点
     4. 返回被遮蔽点的索引

  B. 高度过滤（简单 fallback）：
     不需要相机标定：
     1. 过滤 Z 轴（或配置轴）在 [z_min, z_max] 范围内的点
     2. 配合水平方向密度聚类（可选）识别人体区域
     3. 返回候选点索引

使用示例：
    from preprocess.desensitize.processors.pointcloud import PointCloudDesensitizer

    processor = PointCloudDesensitizer()
    result = processor.process("frame.pcd", output_dir="./output")
    print(f"预留接口，masked_count={result.masked_count}")
"""
from __future__ import annotations

import os

from ..mask import PointCloudMask


class PointCloudDesensitizer:
    """
    点云脱敏处理器（接口预留）。

    当前返回空 mask，实际检测需要选择路线 A（投影法）或 B（高度过滤）实现。
    """

    def process(self, pointcloud_path: str, output_dir: str) -> PointCloudMask:
        """
        处理单帧点云（当前为 stub）。

        参数：
            pointcloud_path: .pcd / .bin / .ply 文件路径
            output_dir:      输出目录

        返回：
            PointCloudMask（masked_indices 为空，mask_path 为 .npz）

        后续实现路线：
            A. 投影法：额外参数 camera_matrix, extrinsic, image_path
            B. 高度过滤：额外参数 z_min=0.3, z_max=2.0（人体高度范围，单位 m）
        """
        import numpy as np
        from ..mask import MaskSaver

        result = PointCloudMask(
            original_path=pointcloud_path,
            masked_indices=np.array([], dtype=np.int64),
            detections=[],
        )
        saver = MaskSaver(output_dir=output_dir)
        saver.save_pointcloud_mask(result)

        # TODO: 实现路线 A —— 投影法
        # from ..base import DesensitizeBackend
        # import numpy as np
        # points = _load_pointcloud(pointcloud_path)          # (N,3) 或 (N,4)
        # proj, valid_idx = _project_to_image(points, camera_matrix, extrinsic, image_wh)
        # image = cv2.imread(image_path)
        # mask = _make_mask(image, backend.detect_image(image))
        # masked_idx = valid_idx[mask[proj[:,1], proj[:,0]] > 0]
        # result.masked_indices = masked_idx

        return result
