"""
轨迹数据清洗模块
支持格式：
  - TUM 格式：timestamp tx ty tz qx qy qz qw（空格分隔）
  - KITTI 格式：3x4 变换矩阵，每行一帧
  - CSV/JSON：含 timestamp, x, y, z 列
清洗项：缺失插值、时间戳修复、跳变检测、平滑去噪
"""
from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from base_cleaner import BaseDataCleaner, DataType, ValidationResult, CleanResult, CleanStatus
from registry import DataTypeRegistry


def _read_tum(file_path: str) -> pd.DataFrame:
    """TUM 轨迹格式：timestamp tx ty tz qx qy qz qw"""
    df = pd.read_csv(file_path, sep=r"\s+", comment="#",
                     names=["timestamp", "tx", "ty", "tz", "qx", "qy", "qz", "qw"])
    return df


def _read_kitti(file_path: str) -> pd.DataFrame:
    """KITTI 位姿格式：12 个数字（3x4 矩阵），提取平移部分"""
    rows = []
    with open(file_path) as f:
        for i, line in enumerate(f):
            vals = list(map(float, line.strip().split()))
            if len(vals) == 12:
                # 变换矩阵：[r00 r01 r02 tx r10 r11 r12 ty r20 r21 r22 tz]
                rows.append({"timestamp": float(i), "tx": vals[3], "ty": vals[7], "tz": vals[11]})
    return pd.DataFrame(rows)


def _detect_format(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".json":
        return "json"
    with open(file_path) as f:
        first_line = f.readline().strip()
    if first_line.startswith("#"):
        return "tum"
    parts = first_line.split()
    if len(parts) == 12:
        return "kitti"
    if len(parts) in (4, 7, 8):
        return "tum"
    return "csv"


def _savitzky_golay_smooth(data: np.ndarray, window: int = 11, poly: int = 3) -> np.ndarray:
    """Savitzky-Golay 平滑（保留轨迹形状，去除高频噪声）"""
    try:
        from scipy.signal import savgol_filter
        if len(data) <= window:
            return data
        return savgol_filter(data, window_length=window, polyorder=poly)
    except ImportError:
        # 降级为移动平均
        kernel = np.ones(min(window, len(data))) / min(window, len(data))
        return np.convolve(data, kernel, mode="same")


@DataTypeRegistry.register
class TrajectoryCleaner(BaseDataCleaner):
    DATA_TYPE = DataType.TRAJECTORY
    SUPPORTED_EXTENSIONS = [".txt", ".csv", ".json", ".tum", ".kitti"]
    DISPLAY_NAME = "运动轨迹"
    DESCRIPTION = "机器人运动轨迹（位置时序），支持 TUM/KITTI/CSV/JSON 格式"

    def default_config(self) -> dict:
        return {
            "interpolate_missing": True,   # 是否插值补全缺失时间步
            "smooth": True,                # 是否平滑去噪
            "smooth_window": 11,           # Savitzky-Golay 窗口大小
            "jump_threshold_m": 1.0,       # 位置跳变检测阈值（米/帧）
            "min_duration_sec": 1.0,       # 轨迹最小有效时长（秒）
        }

    def validate(self, file_path: str) -> ValidationResult:
        size_mb = os.path.getsize(file_path) / 1024 / 1024
        try:
            fmt = _detect_format(file_path)
            if fmt == "tum":
                df = _read_tum(file_path)
            elif fmt == "kitti":
                df = _read_kitti(file_path)
            elif fmt == "json":
                with open(file_path) as f:
                    data = json.load(f)
                df = pd.DataFrame(data)
            else:
                df = pd.read_csv(file_path)

            is_valid = len(df) > 0 and any(c in df.columns for c in ["x", "tx", "0"])
            duration = None
            if "timestamp" in df.columns and len(df) > 1:
                ts = df["timestamp"].astype(float)
                duration = float(ts.iloc[-1] - ts.iloc[0])

            return ValidationResult(
                is_valid=is_valid,
                data_type=DataType.TRAJECTORY,
                detected_format=fmt,
                file_size_mb=round(size_mb, 3),
                estimated_duration_sec=duration,
                reason="" if is_valid else "无法解析为有效轨迹格式",
            )
        except Exception as e:
            return ValidationResult(is_valid=False, data_type=DataType.TRAJECTORY,
                                    reason=str(e), file_size_mb=round(size_mb, 3))

    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        t0 = self._start_timer()
        result = CleanResult(
            status=CleanStatus.SUCCESS,
            data_type=DataType.TRAJECTORY,
            input_path=file_path,
            output_path="",
            original_size_mb=round(os.path.getsize(file_path) / 1024 / 1024, 3),
        )

        # 读取
        fmt = _detect_format(file_path)
        try:
            if fmt == "tum":
                df = _read_tum(file_path)
                pos_cols = ["tx", "ty", "tz"]
            elif fmt == "kitti":
                df = _read_kitti(file_path)
                pos_cols = ["tx", "ty", "tz"]
            elif fmt == "json":
                with open(file_path) as f:
                    df = pd.DataFrame(json.load(f))
                pos_cols = [c for c in ["x", "y", "z"] if c in df.columns]
            else:
                df = pd.read_csv(file_path)
                pos_cols = [c for c in ["x", "y", "z", "tx", "ty", "tz"] if c in df.columns]
        except Exception as e:
            result.status = CleanStatus.FAILED
            result.add_issue("critical", "READ_FAILED", str(e))
            return result

        result.records_before = len(df)

        # 确保时间戳列存在
        ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
        df = df.sort_values(ts_col).reset_index(drop=True)

        # 1. 重复时间戳去除
        dup_count = df.duplicated(subset=[ts_col]).sum()
        df = df.drop_duplicates(subset=[ts_col])
        if dup_count > 0:
            result.add_issue("warning", "DUPLICATE_TIMESTAMPS",
                             f"去除 {dup_count} 个重复时间戳", count=int(dup_count), auto_fixed=True)

        # 2. 缺失值插值
        if config.get("interpolate_missing"):
            missing = df[pos_cols].isnull().sum().sum()
            if missing > 0:
                df[pos_cols] = df[pos_cols].interpolate(method="linear")
                result.add_issue("warning", "MISSING_INTERPOLATED",
                                 f"插值补全 {missing} 个缺失位置值", count=int(missing), auto_fixed=True)

        # 3. 跳变检测
        if len(pos_cols) >= 3 and len(df) > 1:
            positions = df[pos_cols[:3]].values.astype(float)
            diffs = np.linalg.norm(np.diff(positions, axis=0), axis=1)
            jump_mask = diffs > config["jump_threshold_m"]
            jump_count = jump_mask.sum()
            if jump_count > 0:
                severity = "critical" if jump_count > 5 else "warning"
                result.add_issue(severity, "POSITION_JUMPS",
                                 f"检测到 {jump_count} 处位置跳变（>{config['jump_threshold_m']}m/帧）",
                                 count=int(jump_count))

        # 4. 平滑
        if config.get("smooth") and len(df) > config["smooth_window"]:
            for col in pos_cols:
                df[col] = _savitzky_golay_smooth(
                    df[col].values.astype(float),
                    window=config["smooth_window"]
                )
            result.add_issue("info", "SMOOTHED",
                             f"Savitzky-Golay 平滑（窗口={config['smooth_window']}）",
                             auto_fixed=True)

        # 归一化时间戳列至标准 timestamp_ms 格式
        ts_fmt_name = "unknown"
        try:
            from normalizer import normalize_dataframe_timestamps
            df, _, ts_fmt = normalize_dataframe_timestamps(df, ts_column=ts_col, base_ms=None)
            ts_col = "timestamp_ms"  # normalize_dataframe_timestamps 统一输出此列名
            ts_fmt_name = ts_fmt.value
        except (ValueError, ImportError):
            # 相对时间戳需在会话打包时提供基准，跳过归一化
            pass

        # 保存
        out_name = os.path.splitext(os.path.basename(file_path))[0] + "_cleaned.csv"
        out_path = os.path.join(output_dir, out_name)
        df.to_csv(out_path, index=False)

        result.records_after = len(df)
        result.output_path = out_path
        result.cleaned_size_mb = round(os.path.getsize(out_path) / 1024 / 1024, 3)
        result.processing_time_sec = self._elapsed(t0)

        ts = df[ts_col].astype(float)
        duration = float(ts.iloc[-1] - ts.iloc[0]) if len(ts) > 1 else 0.0
        result.metadata = {
            "format_detected": fmt,
            "ts_format_detected": ts_fmt_name,
            "duration_sec": round(duration, 3),
            "sample_count": len(df),
            "position_columns": pos_cols,
        }

        if duration < config.get("min_duration_sec", 1.0):
            result.add_issue("warning", "SHORT_TRAJECTORY",
                             f"轨迹时长 {duration:.2f}s 过短")

        return result

    def get_metadata(self, file_path: str) -> dict:
        try:
            fmt = _detect_format(file_path)
            if fmt == "tum":
                df = _read_tum(file_path)
            elif fmt == "kitti":
                df = _read_kitti(file_path)
            else:
                df = pd.read_csv(file_path)
            ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
            ts = df[ts_col].astype(float)
            return {
                "record_count": len(df),
                "duration_sec": float(ts.iloc[-1] - ts.iloc[0]) if len(ts) > 1 else 0,
                "format": fmt,
            }
        except Exception as e:
            return {"error": str(e)}
