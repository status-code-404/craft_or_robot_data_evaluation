"""
图片脱敏处理器
==============
调用检测后端 → 生成二值 mask → 对原图做匿名化处理 → 保存结果

支持三种匿名化方式：
    pixelate    — 像素化（马赛克），视觉上最明显，推荐
    gaussian    — 高斯模糊，过渡自然
    solid_black — 纯黑色填充，最彻底

使用示例：
    from preprocess.config import default_config
    from preprocess.desensitize.backends.local_model import LocalModelBackend
    from preprocess.desensitize.processors.image import ImageDesensitizer

    cfg = default_config()
    backend = LocalModelBackend(targets=cfg.desensitize.targets,
                                config=cfg.desensitize.local_model)
    processor = ImageDesensitizer(backend=backend, config=cfg.desensitize.output)

    result = processor.process("photo.jpg", output_dir="./output")
    print(f"检测到 {result.detection_count} 个目标")
    print(f"mask: {result.mask_path}")
    print(f"匿名化图: {result.anonymized_path}")
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

from ..base import DesensitizeBackend
from ..mask import ImageMask, MaskSaver

if TYPE_CHECKING:
    from ...config import OutputConfig


# 能被本处理器处理的图片扩展名
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


class ImageDesensitizer:
    """
    图片脱敏处理器。

    工作流：
        1. 读取图片（OpenCV）
        2. 调用 backend.detect_image() → list[Detection]
        3. 在检测框区域生成二值 mask（255 = 敏感区域）
        4. 根据 anonymize_method 对敏感区域做处理
        5. 通过 MaskSaver 写入磁盘
        6. 返回 ImageMask

    示例：
        processor = ImageDesensitizer(backend, config)

        # 处理单张图片
        result = processor.process("frame.jpg", "./output")

        # 批量处理目录
        results = processor.process_dir("./frames", "./output")
        print(f"处理 {len(results)} 张，检测到敏感内容: {sum(r.has_sensitive for r in results)}")
    """

    def __init__(self, backend: DesensitizeBackend, config: "OutputConfig") -> None:
        self._backend = backend
        self._config = config

    def process(self, image_path: str, output_dir: str) -> ImageMask:
        """
        处理单张图片。

        参数：
            image_path: 输入图片路径
            output_dir: 输出目录（自动创建）

        返回：
            ImageMask（包含 mask_path、anonymized_path、detections）
        """
        try:
            import cv2
        except ImportError:
            raise ImportError("图片处理需要 opencv-python：pip install opencv-python")

        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")

        # 检测
        detections = self._backend.detect_image(image)

        # 生成 mask 和匿名化图
        mask_array = _make_mask(image, detections)
        anon_array = _anonymize(image, detections, self._config)

        # 保存
        result = ImageMask(original_path=image_path, detections=detections)
        saver = MaskSaver(output_dir=output_dir, mask_format=self._config.mask_format)
        original_to_save = image if self._config.save_original else None
        saver.save_image_mask(result, mask_array, anon_array, original_to_save)

        return result

    def process_dir(
        self,
        input_dir: str,
        output_dir: str,
        recursive: bool = False,
    ) -> list[ImageMask]:
        """
        批量处理目录下的所有图片。

        参数：
            input_dir:  包含图片文件的目录
            output_dir: 输出目录
            recursive:  是否递归子目录

        返回：
            list[ImageMask]

        示例：
            results = processor.process_dir("./session/frames", "./output/anon")
            sensitive = [r for r in results if r.has_sensitive]
            print(f"发现 {len(sensitive)} 张含敏感信息的图片")
        """
        from pathlib import Path

        root = Path(input_dir)
        files = sorted(root.rglob("*") if recursive else root.iterdir())
        image_files = [
            str(f) for f in files
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ]

        results: list[ImageMask] = []
        total = len(image_files)
        for i, path in enumerate(image_files, 1):
            print(f"[ImageDesensitizer] ({i}/{total}) {os.path.basename(path)}", end="")
            try:
                result = self.process(path, output_dir)
                print(f" — {result.detection_count} 个目标")
                results.append(result)
            except Exception as e:
                print(f" — 失败: {e}")

        return results


# ─────────────────────────────────────────────────────────────────
# 内部工具函数
# ─────────────────────────────────────────────────────────────────

def _make_mask(image: np.ndarray, detections: list) -> np.ndarray:
    """
    生成二值 mask：检测框区域填 255，其余为 0。
    输出形状 H×W，uint8。
    """
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        mask[y1:y2, x1:x2] = 255
    return mask


def _anonymize(image: np.ndarray, detections: list, config: "OutputConfig") -> np.ndarray:
    """
    对检测到的敏感区域做匿名化处理，返回处理后的图片（不修改原图）。
    """
    import cv2
    result = image.copy()
    method = config.anonymize_method

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        if x2 <= x1 or y2 <= y1:
            continue
        roi = result[y1:y2, x1:x2]

        if method == "solid_black":
            roi[:] = 0

        elif method == "gaussian":
            radius = config.gaussian_blur_radius
            # 保证核大小为奇数
            k = radius if radius % 2 == 1 else radius + 1
            roi[:] = cv2.GaussianBlur(roi, (k, k), 0)

        else:  # pixelate（默认）
            block = max(1, config.pixelate_block_size)
            h_roi, w_roi = roi.shape[:2]
            # 缩小后放大实现像素化
            small_h = max(1, h_roi // block)
            small_w = max(1, w_roi // block)
            small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
            roi[:] = cv2.resize(small, (w_roi, h_roi), interpolation=cv2.INTER_NEAREST)

    return result
