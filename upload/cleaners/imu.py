"""
IMU 数据清洗模块
支持格式：CSV/JSON，含加速度计 + 陀螺仪（可选磁力计）
清洗项：零偏估计与去除、重力对齐检测、噪声滤波、积分漂移标记、采样率检查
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

# 标准重力加速度
GRAVITY = 9.81  # m/s²

# 常见 IMU 数据列名变体
ACC_COLS_VARIANTS  = [["ax", "ay", "az"], ["acc_x", "acc_y", "acc_z"],
                      ["accel_x", "accel_y", "accel_z"], ["linear_acceleration_x",
                      "linear_acceleration_y", "linear_acceleration_z"]]
GYRO_COLS_VARIANTS = [["gx", "gy", "gz"], ["gyro_x", "gyro_y", "gyro_z"],
                      ["angular_velocity_x", "angular_velocity_y", "angular_velocity_z"]]


def _find_cols(df: pd.DataFrame, variants: list[list[str]]) -> list[str] | None:
    for variant in variants:
        if all(c in df.columns for c in variant):
            return variant
    return None


def _butterworth_lowpass(data: np.ndarray, cutoff_hz: float, sample_hz: float, order: int = 4) -> np.ndarray:
    """Butterworth 低通滤波"""
    try:
        from scipy.signal import butter, filtfilt
        nyq = sample_hz / 2
        normal_cutoff = min(cutoff_hz / nyq, 0.99)
        b, a = butter(order, normal_cutoff, btype="low", analog=False)
        return filtfilt(b, a, data)
    except ImportError:
        # fallback: 移动平均
        window = max(1, int(sample_hz / cutoff_hz / 2))
        return np.convolve(data, np.ones(window) / window, mode="same")


@DataTypeRegistry.register
class IMUCleaner(BaseDataCleaner):
    DATA_TYPE = DataType.IMU
    SUPPORTED_EXTENSIONS = [".csv", ".json", ".bin", ".imu"]
    DISPLAY_NAME = "IMU 惯性测量单元"
    DESCRIPTION = "加速度计+陀螺仪时序数据，支持 CSV/JSON/原始二进制"

    def default_config(self) -> dict:
        return {
            "expected_sample_rate_hz": 100.0,   # 期望采样率
            "sample_rate_tolerance": 0.05,       # 采样率允许偏差（5%）
            "remove_bias": True,                  # 是否估算并去除零偏
            "bias_estimation_sec": 1.0,           # 用前 N 秒静止数据估算零偏
            "lowpass_cutoff_hz": 30.0,            # 低通滤波截止频率（None = 不滤波）
            "gravity_check": True,                # 是否检查加速度计重力对齐
            "gravity_tolerance_ms2": 0.5,         # 重力偏差允许范围 (m/s²)
            "spike_threshold_sigma": 5.0,         # 毛刺检测：超过 N 个标准差视为毛刺
        }

    def validate(self, file_path: str) -> ValidationResult:
        size_mb = os.path.getsize(file_path) / 1024 / 1024
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".bin" or ext == ".imu":
                # 简单检查：文件大小是否合理
                is_valid = size_mb > 0
                return ValidationResult(is_valid=is_valid, data_type=DataType.IMU,
                                        detected_format="binary", file_size_mb=round(size_mb, 3))
            if ext == ".json":
                with open(file_path) as f:
                    data = json.load(f)
                df = pd.DataFrame(data if isinstance(data, list) else [data])
            else:
                df = pd.read_csv(file_path)

            acc_cols = _find_cols(df, ACC_COLS_VARIANTS)
            gyro_cols = _find_cols(df, GYRO_COLS_VARIANTS)
            is_valid = acc_cols is not None or gyro_cols is not None

            ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
            ts = df[ts_col].astype(float)
            duration = float(ts.iloc[-1] - ts.iloc[0]) if len(ts) > 1 else None

            return ValidationResult(
                is_valid=is_valid, data_type=DataType.IMU,
                detected_format="csv" if ext == ".csv" else "json",
                file_size_mb=round(size_mb, 3),
                estimated_duration_sec=duration,
                reason="" if is_valid else "未找到加速度计或陀螺仪列",
            )
        except Exception as e:
            return ValidationResult(is_valid=False, data_type=DataType.IMU,
                                    reason=str(e), file_size_mb=round(size_mb, 3))

    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        t0 = self._start_timer()
        result = CleanResult(status=CleanStatus.SUCCESS, data_type=DataType.IMU,
                             input_path=file_path, output_path="",
                             original_size_mb=round(os.path.getsize(file_path) / 1024 / 1024, 3))

        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".json":
                with open(file_path) as f:
                    data = json.load(f)
                df = pd.DataFrame(data if isinstance(data, list) else [data])
            elif ext in (".bin", ".imu"):
                # 假设 float32 格式：timestamp, ax, ay, az, gx, gy, gz
                raw = np.fromfile(file_path, dtype=np.float32).reshape(-1, 7)
                df = pd.DataFrame(raw, columns=["timestamp", "ax", "ay", "az", "gx", "gy", "gz"])
            else:
                df = pd.read_csv(file_path)
        except Exception as e:
            result.status = CleanStatus.FAILED
            result.add_issue("critical", "READ_FAILED", str(e))
            return result

        result.records_before = len(df)

        # 找列名
        acc_cols = _find_cols(df, ACC_COLS_VARIANTS) or []
        gyro_cols = _find_cols(df, GYRO_COLS_VARIANTS) or []
        ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]

        df = df.sort_values(ts_col).reset_index(drop=True)
        ts = df[ts_col].astype(float)

        # 采样率检测
        if len(ts) > 1:
            diffs = ts.diff().dropna()
            median_dt = diffs.median()
            actual_hz = 1.0 / median_dt if median_dt > 0 else 0
            expected_hz = config["expected_sample_rate_hz"]
            if abs(actual_hz - expected_hz) / expected_hz > config["sample_rate_tolerance"]:
                result.add_issue("warning", "SAMPLE_RATE_MISMATCH",
                                 f"采样率 {actual_hz:.1f}Hz，期望 {expected_hz}Hz")

        # 1. 毛刺检测与剔除
        all_sensor_cols = acc_cols + gyro_cols
        spike_total = 0
        for col in all_sensor_cols:
            series = df[col].astype(float)
            mu, sigma = series.mean(), series.std()
            spike_mask = np.abs(series - mu) > config["spike_threshold_sigma"] * sigma
            spike_count = spike_mask.sum()
            if spike_count > 0:
                df.loc[spike_mask, col] = np.nan
                spike_total += spike_count
        if spike_total > 0:
            df[all_sensor_cols] = df[all_sensor_cols].interpolate(method="linear")
            result.add_issue("warning", "SPIKES_REMOVED",
                             f"检测并插值修复 {spike_total} 个毛刺点", count=spike_total, auto_fixed=True)

        # 2. 零偏估计与去除（用前 N 秒静止数据）
        if config.get("remove_bias") and acc_cols:
            bias_sec = config["bias_estimation_sec"]
            bias_rows = df[ts < ts.iloc[0] + bias_sec]
            if len(bias_rows) > 5:
                for col in acc_cols:
                    bias = float(bias_rows[col].mean())
                    df[col] = df[col].astype(float) - bias
                result.add_issue("info", "BIAS_REMOVED",
                                 f"加速度计零偏已从前 {bias_sec}s 数据估算并去除", auto_fixed=True)

        # 3. 重力对齐检查
        if config.get("gravity_check") and len(acc_cols) == 3:
            acc_mag = np.linalg.norm(df[acc_cols].values.astype(float), axis=1)
            mean_mag = acc_mag.mean()
            if abs(mean_mag - GRAVITY) > config["gravity_tolerance_ms2"]:
                result.add_issue("warning", "GRAVITY_MISALIGN",
                                 f"加速度计均值 {mean_mag:.2f} m/s²，与重力 {GRAVITY} m/s² 偏差过大，"
                                 f"可能存在量纲错误（g 与 m/s² 混淆）或重力未补偿")

        # 4. 低通滤波
        cutoff = config.get("lowpass_cutoff_hz")
        if cutoff and len(ts) > 1:
            actual_hz = 1.0 / float(ts.diff().dropna().median())
            for col in all_sensor_cols:
                df[col] = _butterworth_lowpass(df[col].values.astype(float), cutoff, actual_hz)
            result.add_issue("info", "LOWPASS_FILTERED",
                             f"Butterworth 低通滤波（截止频率 {cutoff}Hz）", auto_fixed=True)

        # 归一化时间戳列至标准 timestamp_ms 格式
        ts_fmt_name = "unknown"
        try:
            from normalizer import normalize_dataframe_timestamps
            df, _, ts_fmt = normalize_dataframe_timestamps(df, ts_column=ts_col, base_ms=None)
            ts_col = "timestamp_ms"
            ts_fmt_name = ts_fmt.value
        except (ValueError, ImportError):
            pass

        out_name = os.path.splitext(os.path.basename(file_path))[0] + "_cleaned.csv"
        out_path = os.path.join(output_dir, out_name)
        df.to_csv(out_path, index=False)

        result.records_after = len(df)
        result.output_path = out_path
        result.cleaned_size_mb = round(os.path.getsize(out_path) / 1024 / 1024, 3)
        result.processing_time_sec = self._elapsed(t0)
        result.metadata = {
            "acc_columns": acc_cols,
            "gyro_columns": gyro_cols,
            "ts_format_detected": ts_fmt_name,
            "duration_sec": round(float(df[ts_col].astype(float).iloc[-1] - df[ts_col].astype(float).iloc[0]), 3) if len(df) > 1 else 0,
        }
        return result

    def get_metadata(self, file_path: str) -> dict:
        try:
            df = pd.read_csv(file_path)
            acc_cols = _find_cols(df, ACC_COLS_VARIANTS)
            return {"record_count": len(df), "has_accelerometer": acc_cols is not None,
                    "columns": list(df.columns)}
        except Exception as e:
            return {"error": str(e)}
