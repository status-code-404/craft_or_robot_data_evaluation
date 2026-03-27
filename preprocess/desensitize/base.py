"""
脱敏模块抽象层
==============
定义检测结果数据结构和后端抽象基类。

所有后端（local_model / url_api / aliyun）都必须继承 DesensitizeBackend
并实现 detect_image()。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


# ─────────────────────────────────────────────────────────────────
# 检测结果数据模型
# ─────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    """
    单个目标检测结果

    bbox 使用像素坐标（xyxy 格式）：
        (x1, y1, x2, y2) — 左上角和右下角
    """
    label: str                         # "face" | "license_plate" | "person"
    confidence: float                  # 置信度 0.0~1.0
    bbox: tuple[int, int, int, int]    # (x1, y1, x2, y2)
    class_id: int = -1                 # 模型原始类别 ID

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict:
        return {
            "label":      self.label,
            "confidence": round(self.confidence, 4),
            "bbox":       list(self.bbox),
            "class_id":   self.class_id,
        }


# ─────────────────────────────────────────────────────────────────
# 抽象后端基类
# ─────────────────────────────────────────────────────────────────

class DesensitizeBackend(ABC):
    """
    脱敏检测后端抽象基类。

    子类需实现：
        detect_image(image) -> list[Detection]

    detect_pointcloud() 默认为 stub（raise NotImplementedError），
    子类可按需实现投影法或 3D 检测。

    示例（自定义后端）：
        class MyBackend(DesensitizeBackend):
            BACKEND_NAME = "my_backend"

            def detect_image(self, image):
                # 调用你的检测模型
                results = my_model.predict(image)
                return [Detection("face", r.conf, r.bbox) for r in results]

        backend = MyBackend(targets=["face"])
        detections = backend.detect_image(cv2.imread("photo.jpg"))
    """

    # 子类必须声明后端名称（与配置 backend 字段对应）
    BACKEND_NAME: str = ""

    def __init__(self, targets: list[str]) -> None:
        """
        参数：
            targets: 需要检测的目标类别列表，如 ["face", "license_plate"]
        """
        self.targets = targets

    @abstractmethod
    def detect_image(self, image: np.ndarray) -> list[Detection]:
        """
        对图片进行目标检测，返回所有命中 targets 的检测结果。

        参数：
            image: BGR 图像（OpenCV 格式，H×W×3，uint8）

        返回：
            list[Detection]，按置信度降序排列

        注意：
            - 只返回 targets 中包含的类别
            - 不修改输入图像
        """

    def detect_pointcloud(
        self,
        points: np.ndarray,
        camera_matrix: np.ndarray | None = None,
        extrinsic: np.ndarray | None = None,
    ) -> list[int]:
        """
        点云脱敏检测（预留接口）。

        默认实现抛出 NotImplementedError。
        子类可实现：
          - 投影法：将点云投影到图像平面，用 detect_image 结果反投影
          - 3D 检测：直接在 3D 空间中检测人体/车辆

        参数：
            points:        点云数组，shape (N, 3) 或 (N, 4)，XYZ[I] 格式
            camera_matrix: 相机内参矩阵 (3, 3)，投影法时必须提供
            extrinsic:     LiDAR→Camera 外参矩阵 (4, 4)，投影法时必须提供

        返回：
            被遮蔽点的索引列表 list[int]
        """
        raise NotImplementedError(
            f"后端 '{self.BACKEND_NAME}' 尚未实现 detect_pointcloud()。"
            "点云脱敏需要实现投影法或 3D 检测模型。"
        )

    def warmup(self) -> None:
        """
        模型预热（可选）。在第一次推理前调用，减少首帧延迟。
        子类按需覆盖。
        """

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(targets={self.targets})"
