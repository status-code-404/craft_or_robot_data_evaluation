"""
点云数据清洗模块（LiDAR）
支持格式：.pcd, .ply, .las, .bin (Velodyne), .xyz
清洗项：NaN/Inf 点剔除、离群点滤波、体素降采样
"""
from __future__ import annotations
import os
import struct
import numpy as np
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from base_cleaner import BaseDataCleaner, DataType, ValidationResult, CleanResult, CleanStatus
from registry import DataTypeRegistry


def _read_pcd(file_path: str) -> np.ndarray:
    """读取 PCD 文件，返回 (N, 3+) 的 numpy 数组"""
    try:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(file_path)
        return np.asarray(pcd.points)
    except ImportError:
        pass
    # 手动解析 ASCII PCD
    with open(file_path, "r", errors="ignore") as f:
        lines = f.readlines()
    data_start = next(i for i, l in enumerate(lines) if l.strip() == "DATA ascii") + 1
    points = []
    for line in lines[data_start:]:
        vals = line.strip().split()
        if len(vals) >= 3:
            try:
                points.append([float(v) for v in vals[:3]])
            except ValueError:
                continue
    return np.array(points)


def _read_bin(file_path: str) -> np.ndarray:
    """读取 Velodyne .bin 格式（x,y,z,intensity，float32）"""
    pts = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
    return pts[:, :3]  # 只取 xyz


def _read_xyz(file_path: str) -> np.ndarray:
    """读取空格分隔的 xyz 文本"""
    return np.loadtxt(file_path, usecols=(0, 1, 2))


def _save_xyz(points: np.ndarray, out_path: str):
    np.savetxt(out_path, points, fmt="%.6f", delimiter=" ")


def _statistical_outlier_removal(points: np.ndarray, k: int = 20, std_ratio: float = 2.0) -> np.ndarray:
    """
    统计离群点去除（Open3D 的 Python 纯实现版）
    对每个点计算其 k 近邻平均距离，超过 mean+std_ratio*std 的点视为离群点
    """
    if len(points) < k + 1:
        return points
    try:
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=k + 1).fit(points)
        distances, _ = nbrs.kneighbors(points)
        mean_dists = distances[:, 1:].mean(axis=1)  # 排除自身
        mu, sigma = mean_dists.mean(), mean_dists.std()
        mask = mean_dists <= mu + std_ratio * sigma
        return points[mask]
    except ImportError:
        # 没有 sklearn：简单用距离原点的距离过滤（较粗糙）
        dists = np.linalg.norm(points, axis=1)
        mu, sigma = dists.mean(), dists.std()
        return points[np.abs(dists - mu) <= 3 * sigma]


def _voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """体素降采样：每个体素内只保留一个点"""
    if voxel_size <= 0:
        return points
    min_pt = points.min(axis=0)
    voxel_indices = np.floor((points - min_pt) / voxel_size).astype(int)
    # 用字典去重
    seen = {}
    for i, idx in enumerate(map(tuple, voxel_indices)):
        if idx not in seen:
            seen[idx] = i
    return points[list(seen.values())]


@DataTypeRegistry.register
class PointCloudCleaner(BaseDataCleaner):
    DATA_TYPE = DataType.POINT_CLOUD
    SUPPORTED_EXTENSIONS = [".pcd", ".ply", ".las", ".bin", ".xyz"]
    DISPLAY_NAME = "激光雷达点云"
    DESCRIPTION = "LiDAR 采集的三维点云数据，支持 PCD/PLY/LAS/Velodyne-BIN/XYZ"

    def default_config(self) -> dict:
        return {
            "remove_nan": True,
            "remove_outliers": True,
            "outlier_k": 20,               # 统计离群点：k 近邻
            "outlier_std_ratio": 2.0,      # 超过 mean+n*std 视为离群
            "voxel_size": 0.05,            # 体素降采样尺寸（米），0 = 不降采样
            "max_range_m": 200.0,          # 最大有效距离（米），超出剔除
            "min_range_m": 0.1,            # 最小有效距离（米），太近剔除（可能是雷达自身遮挡）
        }

    def validate(self, file_path: str) -> ValidationResult:
        size_mb = os.path.getsize(file_path) / 1024 / 1024
        ext = os.path.splitext(file_path)[1].lower()
        fmt = ext.lstrip(".")

        # .bin 文件需要能被 4*float32 整除
        if ext == ".bin":
            fsize = os.path.getsize(file_path)
            is_valid = fsize % 16 == 0 and fsize > 0
            return ValidationResult(is_valid=is_valid, data_type=DataType.POINT_CLOUD,
                                    detected_format="velodyne_bin", file_size_mb=round(size_mb, 3),
                                    reason="" if is_valid else "文件大小不符合 Velodyne bin 格式（非 16 字节倍数）")

        # .pcd：检查文件头
        if ext == ".pcd":
            try:
                with open(file_path, "rb") as f:
                    header = f.read(512).decode("ascii", errors="ignore")
                is_valid = "VERSION" in header and "DATA" in header
            except Exception:
                is_valid = False
            return ValidationResult(is_valid=is_valid, data_type=DataType.POINT_CLOUD,
                                    detected_format="pcd", file_size_mb=round(size_mb, 3))

        # 其余格式假设可读
        return ValidationResult(is_valid=True, data_type=DataType.POINT_CLOUD,
                                detected_format=fmt, file_size_mb=round(size_mb, 3))

    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        t0 = self._start_timer()
        ext = os.path.splitext(file_path)[1].lower()
        result = CleanResult(
            status=CleanStatus.SUCCESS,
            data_type=DataType.POINT_CLOUD,
            input_path=file_path,
            output_path="",
            original_size_mb=round(os.path.getsize(file_path) / 1024 / 1024, 3),
        )

        # 读取
        try:
            if ext == ".bin":
                points = _read_bin(file_path)
            elif ext == ".xyz":
                points = _read_xyz(file_path)
            elif ext in (".pcd", ".ply", ".las"):
                points = _read_pcd(file_path)
            else:
                points = _read_xyz(file_path)
        except Exception as e:
            result.status = CleanStatus.FAILED
            result.add_issue("critical", "READ_FAILED", str(e))
            return result

        result.records_before = len(points)

        # 1. NaN / Inf 去除
        if config.get("remove_nan"):
            mask = np.isfinite(points).all(axis=1)
            nan_count = (~mask).sum()
            points = points[mask]
            if nan_count > 0:
                result.add_issue("warning", "NAN_POINTS_REMOVED",
                                 f"剔除 {nan_count} 个 NaN/Inf 点", count=int(nan_count), auto_fixed=True)

        # 2. 距离范围过滤
        dists = np.linalg.norm(points, axis=1)
        range_mask = (dists >= config["min_range_m"]) & (dists <= config["max_range_m"])
        out_of_range = (~range_mask).sum()
        points = points[range_mask]
        if out_of_range > 0:
            result.add_issue("info", "OUT_OF_RANGE_REMOVED",
                             f"剔除 {out_of_range} 个超出距离范围的点", count=int(out_of_range), auto_fixed=True)

        # 3. 统计离群点去除
        before_outlier = len(points)
        if config.get("remove_outliers") and len(points) > config["outlier_k"] + 1:
            points = _statistical_outlier_removal(points, config["outlier_k"], config["outlier_std_ratio"])
            outlier_count = before_outlier - len(points)
            if outlier_count > 0:
                result.add_issue("info", "OUTLIERS_REMOVED",
                                 f"统计离群点过滤：剔除 {outlier_count} 点", count=outlier_count, auto_fixed=True)

        # 4. 体素降采样
        before_voxel = len(points)
        voxel_size = config.get("voxel_size", 0)
        if voxel_size > 0:
            points = _voxel_downsample(points, voxel_size)
            reduced = before_voxel - len(points)
            if reduced > 0:
                result.add_issue("info", "VOXEL_DOWNSAMPLED",
                                 f"体素降采样（{voxel_size}m）：{before_voxel} → {len(points)} 点",
                                 count=reduced, auto_fixed=True)

        # 保存（统一保存为 .xyz 格式）
        out_name = os.path.splitext(os.path.basename(file_path))[0] + "_cleaned.xyz"
        out_path = os.path.join(output_dir, out_name)
        _save_xyz(points, out_path)

        result.records_after = len(points)
        result.output_path = out_path
        result.cleaned_size_mb = round(os.path.getsize(out_path) / 1024 / 1024, 3)
        result.processing_time_sec = self._elapsed(t0)
        result.metadata = {
            "point_count": len(points),
            "bbox_min": points.min(axis=0).tolist(),
            "bbox_max": points.max(axis=0).tolist(),
            "voxel_size_used": voxel_size,
        }

        if len(points) == 0:
            result.status = CleanStatus.FAILED
            result.add_issue("critical", "NO_VALID_POINTS", "清洗后无有效点")

        return result

    def get_metadata(self, file_path: str) -> dict:
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".bin":
                points = _read_bin(file_path)
            else:
                points = _read_pcd(file_path)
            return {
                "point_count": len(points),
                "bbox_min": points.min(axis=0).tolist() if len(points) else None,
                "bbox_max": points.max(axis=0).tolist() if len(points) else None,
            }
        except Exception as e:
            return {"error": str(e)}
