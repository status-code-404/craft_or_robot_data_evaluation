"""
深度图清洗模块
支持格式：.png（16-bit）、.npy、.exr、.tiff
清洗项：无效深度值剔除、深度范围裁剪、孔洞修复（inpainting）、时间对齐
"""
from __future__ import annotations
import os
import numpy as np
import cv2
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from base_cleaner import BaseDataCleaner, DataType, ValidationResult, CleanResult, CleanStatus
from registry import DataTypeRegistry


def _read_depth(file_path: str) -> np.ndarray:
    """统一读取深度图，返回 float32 二维数组（单位：mm 或 m 视来源而定）"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".npy":
        return np.load(file_path).astype(np.float32)
    if ext == ".exr":
        depth = cv2.imread(file_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        return depth[:, :, 0].astype(np.float32) if depth.ndim == 3 else depth.astype(np.float32)
    # .png / .tiff：尝试 16-bit
    depth = cv2.imread(file_path, cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise ValueError(f"无法读取深度图: {file_path}")
    return depth.astype(np.float32)


def _fill_holes(depth: np.ndarray, invalid_mask: np.ndarray) -> np.ndarray:
    """用 OpenCV inpainting 填充无效区域（孔洞）"""
    # inpaint 需要 uint8 mask
    mask_uint8 = (invalid_mask * 255).astype(np.uint8)

    # 深度值先归一化到 uint16 范围
    valid = depth[~invalid_mask]
    if len(valid) == 0:
        return depth

    d_max = valid.max()
    if d_max == 0:
        return depth

    depth_norm = np.clip(depth / d_max, 0, 1)
    depth_16 = (depth_norm * 65535).astype(np.uint16)
    depth_bgr = cv2.cvtColor(depth_16, cv2.COLOR_GRAY2BGR)

    filled = cv2.inpaint(depth_bgr, mask_uint8, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    filled_gray = cv2.cvtColor(filled, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return filled_gray / 65535.0 * d_max


@DataTypeRegistry.register
class DepthCleaner(BaseDataCleaner):
    DATA_TYPE = DataType.DEPTH
    SUPPORTED_EXTENSIONS = [".png", ".tiff", ".tif", ".npy", ".exr"]
    DISPLAY_NAME = "深度图"
    DESCRIPTION = "RGB-D 或激光雷达投影深度图，支持 16-bit PNG/TIFF/NPY/EXR"

    def default_config(self) -> dict:
        return {
            "min_depth": 0.1,          # 有效深度最小值（m 或与数据单位一致）
            "max_depth": 10.0,         # 有效深度最大值
            "fill_holes": True,        # 是否填补无效区域
            "hole_fill_method": "inpaint",  # "inpaint" | "nearest" | "none"
            "invalid_value": 0,        # 表示无效深度的值（通常为 0）
        }

    def validate(self, file_path: str) -> ValidationResult:
        size_mb = os.path.getsize(file_path) / 1024 / 1024
        ext = os.path.splitext(file_path)[1].lower()
        try:
            depth = _read_depth(file_path)
            is_valid = depth.ndim == 2 and depth.size > 0
            return ValidationResult(
                is_valid=is_valid,
                data_type=DataType.DEPTH,
                detected_format=ext.lstrip("."),
                file_size_mb=round(size_mb, 3),
                reason="" if is_valid else "非二维深度图",
            )
        except Exception as e:
            return ValidationResult(is_valid=False, data_type=DataType.DEPTH,
                                    reason=str(e), file_size_mb=round(size_mb, 3))

    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        t0 = self._start_timer()
        result = CleanResult(status=CleanStatus.SUCCESS, data_type=DataType.DEPTH,
                             input_path=file_path, output_path="",
                             original_size_mb=round(os.path.getsize(file_path) / 1024 / 1024, 3))

        try:
            depth = _read_depth(file_path)
        except Exception as e:
            result.status = CleanStatus.FAILED
            result.add_issue("critical", "READ_FAILED", str(e))
            return result

        h, w = depth.shape
        result.records_before = depth.size

        # 1. 标记无效像素
        invalid_val = config.get("invalid_value", 0)
        invalid_mask = (depth == invalid_val) | (depth < config["min_depth"]) | (depth > config["max_depth"])
        invalid_count = int(invalid_mask.sum())
        invalid_ratio = invalid_count / depth.size

        if invalid_count > 0:
            sev = "critical" if invalid_ratio > 0.5 else ("warning" if invalid_ratio > 0.2 else "info")
            result.add_issue(sev, "INVALID_DEPTH_PIXELS",
                             f"{invalid_count} 个无效深度像素（{invalid_ratio:.1%}）", count=invalid_count)
            # 先将无效值置 0
            depth[invalid_mask] = 0

        # 2. 深度范围截断
        depth = np.clip(depth, 0, config["max_depth"])

        # 3. 孔洞填充
        if config.get("fill_holes") and invalid_count > 0:
            method = config.get("hole_fill_method", "inpaint")
            if method == "inpaint":
                depth = _fill_holes(depth, invalid_mask)
                result.add_issue("info", "HOLES_FILLED",
                                 f"inpainting 修复 {invalid_count} 个无效像素", auto_fixed=True)
            elif method == "nearest":
                # 最近邻插值（快速但效果较差）
                from scipy.ndimage import distance_transform_edt
                ind = distance_transform_edt(invalid_mask, return_distances=False, return_indices=True)
                depth = depth[tuple(ind)]
                result.add_issue("info", "HOLES_FILLED_NEAREST",
                                 "最近邻插值修复无效像素", auto_fixed=True)

        # 保存为 .npy（保留精度）
        out_name = os.path.splitext(os.path.basename(file_path))[0] + "_cleaned.npy"
        out_path = os.path.join(output_dir, out_name)
        np.save(out_path, depth.astype(np.float32))

        result.records_after = int((depth > 0).sum())
        result.output_path = out_path
        result.cleaned_size_mb = round(os.path.getsize(out_path) / 1024 / 1024, 3)
        result.processing_time_sec = self._elapsed(t0)
        result.metadata = {
            "resolution": f"{w}x{h}",
            "valid_pixel_ratio": round(1 - invalid_ratio, 4),
            "depth_range_m": [float(depth[depth > 0].min()) if (depth > 0).any() else 0,
                              float(depth.max())],
        }
        if invalid_ratio > 0.8:
            result.status = CleanStatus.PARTIAL
            result.add_issue("critical", "HIGH_INVALID_RATIO",
                             f"无效深度像素占比 {invalid_ratio:.1%}，深度图质量极低")

        return result

    def get_metadata(self, file_path: str) -> dict:
        try:
            depth = _read_depth(file_path)
            valid = depth[depth > 0]
            return {
                "resolution": f"{depth.shape[1]}x{depth.shape[0]}",
                "valid_pixel_count": int((depth > 0).sum()),
                "depth_range": [float(valid.min()), float(valid.max())] if len(valid) else [0, 0],
            }
        except Exception as e:
            return {"error": str(e)}
