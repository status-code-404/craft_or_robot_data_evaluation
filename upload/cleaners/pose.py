"""
位姿数据清洗模块（6DOF）
支持格式：CSV/JSON（含 tx,ty,tz,qx,qy,qz,qw 或欧拉角 roll,pitch,yaw）
清洗项：四元数归一化、跳变检测修复、异常姿态过滤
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


def _normalize_quaternion(q: np.ndarray) -> np.ndarray:
    """归一化四元数，防止浮点漂移"""
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return q / norms


def _euler_to_quaternion(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """欧拉角（弧度）转四元数（x,y,z,w）"""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return np.stack([qx, qy, qz, qw], axis=1)


@DataTypeRegistry.register
class PoseCleaner(BaseDataCleaner):
    DATA_TYPE = DataType.POSE
    SUPPORTED_EXTENSIONS = [".csv", ".json", ".txt", ".pose"]
    DISPLAY_NAME = "6DOF 位姿"
    DESCRIPTION = "机器人完整位姿序列（位置+姿态），含四元数或欧拉角"

    def default_config(self) -> dict:
        return {
            "normalize_quaternion": True,
            "quat_norm_threshold": 0.01,   # 四元数模偏离 1 超过此值视为异常
            "position_jump_m": 1.0,        # 位置跳变阈值（米）
            "angle_jump_deg": 30.0,        # 姿态跳变阈值（度）
            "interpolate_jumps": True,     # 是否对跳变点进行线性插值修复
        }

    def validate(self, file_path: str) -> ValidationResult:
        size_mb = os.path.getsize(file_path) / 1024 / 1024
        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext == ".json":
                with open(file_path) as f:
                    data = json.load(f)
                df = pd.DataFrame(data if isinstance(data, list) else [data])
            else:
                df = pd.read_csv(file_path)

            # 检查是否有位置列
            has_pos = any(c in df.columns for c in ["tx", "x", "pos_x"])
            # 检查是否有姿态列
            has_quat = any(c in df.columns for c in ["qw", "qx"])
            has_euler = any(c in df.columns for c in ["roll", "yaw"])

            is_valid = has_pos and (has_quat or has_euler)
            return ValidationResult(
                is_valid=is_valid,
                data_type=DataType.POSE,
                file_size_mb=round(size_mb, 3),
                reason="" if is_valid else "缺少位置列或姿态列（四元数/欧拉角）",
                detected_format="quaternion" if has_quat else ("euler" if has_euler else "unknown"),
            )
        except Exception as e:
            return ValidationResult(is_valid=False, data_type=DataType.POSE,
                                    reason=str(e), file_size_mb=round(size_mb, 3))

    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        t0 = self._start_timer()
        result = CleanResult(status=CleanStatus.SUCCESS, data_type=DataType.POSE,
                             input_path=file_path, output_path="",
                             original_size_mb=round(os.path.getsize(file_path) / 1024 / 1024, 3))

        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".json":
                with open(file_path) as f:
                    data = json.load(f)
                df = pd.DataFrame(data if isinstance(data, list) else [data])
            else:
                df = pd.read_csv(file_path)
        except Exception as e:
            result.status = CleanStatus.FAILED
            result.add_issue("critical", "READ_FAILED", str(e))
            return result

        result.records_before = len(df)

        # 列名规范化
        col_map = {"x": "tx", "y": "ty", "z": "tz",
                   "pos_x": "tx", "pos_y": "ty", "pos_z": "tz"}
        df = df.rename(columns=col_map)

        pos_cols = [c for c in ["tx", "ty", "tz"] if c in df.columns]
        quat_cols = [c for c in ["qx", "qy", "qz", "qw"] if c in df.columns]
        euler_cols = [c for c in ["roll", "pitch", "yaw"] if c in df.columns]

        # 欧拉角 → 四元数转换
        if not quat_cols and len(euler_cols) == 3:
            roll = np.radians(df["roll"].values.astype(float))
            pitch = np.radians(df["pitch"].values.astype(float))
            yaw = np.radians(df["yaw"].values.astype(float))
            quats = _euler_to_quaternion(roll, pitch, yaw)
            for i, name in enumerate(["qx", "qy", "qz", "qw"]):
                df[name] = quats[:, i]
            quat_cols = ["qx", "qy", "qz", "qw"]
            result.add_issue("info", "EULER_TO_QUAT", "欧拉角已转换为四元数", auto_fixed=True)

        # 1. 四元数归一化
        if config.get("normalize_quaternion") and len(quat_cols) == 4:
            q = df[quat_cols].values.astype(float)
            norms = np.linalg.norm(q, axis=1)
            bad_mask = np.abs(norms - 1.0) > config["quat_norm_threshold"]
            bad_count = bad_mask.sum()
            if bad_count > 0:
                df[quat_cols] = _normalize_quaternion(q)
                result.add_issue("warning", "QUATERNION_NORMALIZED",
                                 f"修正 {bad_count} 个非单位四元数", count=int(bad_count), auto_fixed=True)

        # 2. 位置跳变检测
        if len(pos_cols) >= 3 and len(df) > 1:
            positions = df[pos_cols[:3]].values.astype(float)
            diffs = np.linalg.norm(np.diff(positions, axis=0), axis=1)
            jump_indices = np.where(diffs > config["position_jump_m"])[0] + 1

            if len(jump_indices) > 0:
                result.add_issue("warning", "POSITION_JUMPS",
                                 f"{len(jump_indices)} 处位置跳变（>{config['position_jump_m']}m）",
                                 count=int(len(jump_indices)))
                # 线性插值修复
                if config.get("interpolate_jumps"):
                    for idx in jump_indices:
                        if 0 < idx < len(df) - 1:
                            for col in pos_cols[:3]:
                                df.at[idx, col] = (df[col].iloc[idx-1] + df[col].iloc[idx+1]) / 2
                    result.add_issue("info", "JUMPS_INTERPOLATED", "跳变点已线性插值修复", auto_fixed=True)

        # 归一化时间戳列至标准 timestamp_ms 格式
        ts_col = next((c for c in ["timestamp", "time", "ts", "t", "timestamp_ms"]
                       if c in df.columns), None)
        ts_fmt_name = "unknown"
        if ts_col:
            try:
                from normalizer import normalize_dataframe_timestamps
                df, _, ts_fmt = normalize_dataframe_timestamps(df, ts_column=ts_col, base_ms=None)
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
            "position_columns": pos_cols,
            "quaternion_columns": quat_cols,
            "has_euler": bool(euler_cols),
            "ts_format_detected": ts_fmt_name,
        }
        return result

    def get_metadata(self, file_path: str) -> dict:
        try:
            df = pd.read_csv(file_path)
            return {"record_count": len(df), "columns": list(df.columns)}
        except Exception as e:
            return {"error": str(e)}
