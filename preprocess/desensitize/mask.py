"""
脱敏输出数据模型
================
ImageMask / PointCloudMask 记录脱敏结果，MaskSaver 负责将结果写入磁盘。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import Detection


# ─────────────────────────────────────────────────────────────────
# 数据模型
# ─────────────────────────────────────────────────────────────────

@dataclass
class ImageMask:
    """
    图片脱敏结果

    文件布局（以 photo.jpg 为例，输出到 /output/）：
        /output/photo_mask.png         — 二值 mask（敏感区域白色）
        /output/photo_anon.jpg         — 匿名化图片（模糊/黑块）
        /output/photo.jpg              — 原始文件副本（save_original=True 时）
        /output/photo_detections.json  — 检测详情
    """
    original_path: str                      # 原始图片路径
    mask_path: str = ""                     # 二值 mask PNG 路径
    anonymized_path: str = ""              # 匿名化图片路径
    detections: list[Detection] = field(default_factory=list)

    @property
    def detection_count(self) -> int:
        return len(self.detections)

    @property
    def has_sensitive(self) -> bool:
        return len(self.detections) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_path":    self.original_path,
            "mask_path":        self.mask_path,
            "anonymized_path":  self.anonymized_path,
            "detection_count":  self.detection_count,
            "detections":       [d.to_dict() for d in self.detections],
        }


@dataclass
class PointCloudMask:
    """
    点云脱敏结果（预留，当前为 stub）

    mask_path 为 .npz 文件，包含 masked_indices 数组。
    """
    original_path: str
    masked_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    mask_path: str = ""
    detections: list = field(default_factory=list)

    @property
    def masked_count(self) -> int:
        return len(self.masked_indices)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_path": self.original_path,
            "mask_path":     self.mask_path,
            "masked_count":  self.masked_count,
        }


# ─────────────────────────────────────────────────────────────────
# Mask 保存工具
# ─────────────────────────────────────────────────────────────────

class MaskSaver:
    """
    将 ImageMask / PointCloudMask 写入磁盘。

    示例：
        saver = MaskSaver(output_dir="/data/anon", mask_format="png")
        saver.save_image_mask(mask, image_array, anon_image_array)
        saver.save_pointcloud_mask(pc_mask)
    """

    def __init__(self, output_dir: str, mask_format: str = "png") -> None:
        self.output_dir = output_dir
        self.mask_format = mask_format  # png | json
        os.makedirs(output_dir, exist_ok=True)

    def _stem(self, path: str) -> str:
        """提取文件名主干（不含扩展名）"""
        return os.path.splitext(os.path.basename(path))[0]

    def save_image_mask(
        self,
        mask_result: ImageMask,
        mask_array: np.ndarray,
        anonymized_array: np.ndarray,
        original_array: np.ndarray | None = None,
    ) -> None:
        """
        保存图片脱敏结果到磁盘。

        参数：
            mask_result:      ImageMask 对象（路径字段将被填充）
            mask_array:       二值 mask，H×W，uint8（0 或 255）
            anonymized_array: 匿名化后的图片，H×W×3，uint8，BGR
            original_array:   原始图片（save_original=True 时传入）
        """
        try:
            import cv2
        except ImportError:
            raise ImportError("保存图片 mask 需要 opencv-python：pip install opencv-python")

        stem = self._stem(mask_result.original_path)
        _, ext = os.path.splitext(mask_result.original_path)
        ext = ext or ".jpg"

        if self.mask_format == "png":
            # 二值 mask PNG
            mask_path = os.path.join(self.output_dir, f"{stem}_mask.png")
            cv2.imwrite(mask_path, mask_array)
            mask_result.mask_path = mask_path

        elif self.mask_format == "json":
            # Bbox 列表 JSON（不保存 mask 图）
            mask_path = os.path.join(self.output_dir, f"{stem}_detections.json")
            with open(mask_path, "w", encoding="utf-8") as f:
                json.dump([d.to_dict() for d in mask_result.detections], f, ensure_ascii=False, indent=2)
            mask_result.mask_path = mask_path

        # 匿名化图片
        anon_path = os.path.join(self.output_dir, f"{stem}_anon{ext}")
        cv2.imwrite(anon_path, anonymized_array)
        mask_result.anonymized_path = anon_path

        # 原始文件副本
        if original_array is not None:
            orig_path = os.path.join(self.output_dir, f"{stem}{ext}")
            cv2.imwrite(orig_path, original_array)

        # 检测详情 JSON（始终保存）
        det_path = os.path.join(self.output_dir, f"{stem}_detections.json")
        with open(det_path, "w", encoding="utf-8") as f:
            json.dump(mask_result.to_dict(), f, ensure_ascii=False, indent=2)

    def save_pointcloud_mask(self, mask_result: PointCloudMask) -> None:
        """
        保存点云 mask（masked_indices 数组）为 .npz 文件。
        """
        stem = self._stem(mask_result.original_path)
        mask_path = os.path.join(self.output_dir, f"{stem}_mask.npz")
        np.savez_compressed(mask_path, masked_indices=mask_result.masked_indices)
        mask_result.mask_path = mask_path
