"""
【插件示例】自定义力矩传感器数据清洗模块
=====================================================
演示最简化的插件写法（力矩数据较简单，适合作为入门模板）

支持格式：CSV（含 fx, fy, fz, tx, ty, tz 列）
清洗项：量程过载检测、零漂补偿、低频噪声滤波
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from base_cleaner import BaseDataCleaner, DataType, ValidationResult, CleanResult, CleanStatus
from registry import DataTypeRegistry


@DataTypeRegistry.register
class ForceTorqueCleaner(BaseDataCleaner):
    """
    力矩传感器数据清洗模块

    期望输入格式（CSV）：
        timestamp, fx, fy, fz, tx, ty, tz
        单位：N（力）、N·m（力矩）
    """
    DATA_TYPE            = DataType.FORCE_TORQUE
    SUPPORTED_EXTENSIONS = [".csv", ".json", ".ft"]
    DISPLAY_NAME         = "力矩传感器"
    DESCRIPTION          = "末端执行器力矩传感器数据（fx/fy/fz + tx/ty/tz）"

    FORCE_COLS  = ["fx", "fy", "fz"]
    TORQUE_COLS = ["tx", "ty", "tz"]

    def default_config(self) -> dict:
        return {
            "max_force_n":   500.0,    # 力量程（N），超出视为过载
            "max_torque_nm": 50.0,     # 力矩量程（N·m）
            "zero_drift_sec": 0.5,     # 用前 N 秒数据估算零漂
            "remove_overload": True,   # 过载点插值
            "lowpass_cutoff_hz": 50.0, # 低通滤波截止频率
        }

    def validate(self, file_path: str) -> ValidationResult:
        size_mb = os.path.getsize(file_path) / 1024 / 1024
        try:
            df = pd.read_csv(file_path, nrows=5)
            has_force  = all(c in df.columns for c in self.FORCE_COLS)
            has_torque = all(c in df.columns for c in self.TORQUE_COLS)
            is_valid   = has_force or has_torque
            return ValidationResult(
                is_valid=is_valid,
                data_type=DataType.FORCE_TORQUE,
                detected_format="csv",
                file_size_mb=round(size_mb, 3),
                reason="" if is_valid else f"需要列 {self.FORCE_COLS} 或 {self.TORQUE_COLS}",
            )
        except Exception as e:
            return ValidationResult(is_valid=False, data_type=DataType.FORCE_TORQUE,
                                    reason=str(e), file_size_mb=round(size_mb, 3))

    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        t0 = self._start_timer()
        result = CleanResult(
            status=CleanStatus.SUCCESS, data_type=DataType.FORCE_TORQUE,
            input_path=file_path, output_path="",
            original_size_mb=round(os.path.getsize(file_path) / 1024 / 1024, 3),
        )

        df = pd.read_csv(file_path)
        result.records_before = len(df)
        ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
        ts = df[ts_col].astype(float)

        force_cols  = [c for c in self.FORCE_COLS  if c in df.columns]
        torque_cols = [c for c in self.TORQUE_COLS if c in df.columns]

        # 1. 零漂补偿
        bias_rows = df[ts <= ts.iloc[0] + config["zero_drift_sec"]]
        for col in force_cols + torque_cols:
            df[col] = df[col].astype(float) - bias_rows[col].mean()
        result.add_issue("info", "ZERO_DRIFT_REMOVED", "零漂已补偿", auto_fixed=True)

        # 2. 过载检测与插值
        if config.get("remove_overload"):
            overload = pd.Series(False, index=df.index)
            for col in force_cols:
                overload |= df[col].abs() > config["max_force_n"]
            for col in torque_cols:
                overload |= df[col].abs() > config["max_torque_nm"]
            count = int(overload.sum())
            if count > 0:
                df.loc[overload, force_cols + torque_cols] = np.nan
                df[force_cols + torque_cols] = df[force_cols + torque_cols].interpolate()
                result.add_issue("warning", "OVERLOAD_REMOVED",
                                 f"{count} 个过载点已插值修复", count=count, auto_fixed=True)

        # 3. 低通滤波（复用 imu 中的工具函数）
        try:
            from scipy.signal import butter, filtfilt
            hz = 1.0 / float(ts.diff().dropna().median())
            cutoff = config["lowpass_cutoff_hz"]
            nyq = hz / 2
            b, a = butter(4, min(cutoff / nyq, 0.99), btype="low")
            for col in force_cols + torque_cols:
                df[col] = filtfilt(b, a, df[col].values.astype(float))
            result.add_issue("info", "LOWPASS_FILTERED",
                             f"Butterworth 低通滤波 ({cutoff}Hz)", auto_fixed=True)
        except Exception:
            pass

        out_name = os.path.splitext(os.path.basename(file_path))[0] + "_cleaned.csv"
        out_path = os.path.join(output_dir, out_name)
        df.to_csv(out_path, index=False)

        result.records_after = len(df)
        result.output_path = out_path
        result.cleaned_size_mb = round(os.path.getsize(out_path) / 1024 / 1024, 3)
        result.processing_time_sec = self._elapsed(t0)
        result.metadata = {
            "force_rms_n": {c: round(float(np.sqrt((df[c]**2).mean())), 4) for c in force_cols},
        }
        return result

    def get_metadata(self, file_path: str) -> dict:
        try:
            df = pd.read_csv(file_path)
            return {"record_count": len(df), "columns": list(df.columns)}
        except Exception as e:
            return {"error": str(e)}
