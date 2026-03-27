"""
传感器数据质量分析工具
支持 CSV / JSON 格式的时序传感器数据
分析：完整性、异常值、数据缺口、采样率稳定性
"""
import json
import numpy as np
import pandas as pd
from typing import List, Optional
from io import StringIO


def _detect_gaps(timestamps: pd.Series, expected_interval_ms: float, threshold_factor: float = 3.0) -> List[dict]:
    """检测时间戳序列中的数据缺口"""
    diffs = timestamps.diff().dropna()
    threshold = expected_interval_ms * threshold_factor
    gap_indices = diffs[diffs > threshold].index

    gaps = []
    for idx in gap_indices:
        loc = timestamps.index.get_loc(idx)
        gaps.append({
            "start_time": float(timestamps.iloc[loc - 1]),
            "end_time": float(timestamps.iloc[loc]),
            "gap_ms": round(float(diffs[idx]), 2)
        })
    return gaps


def _detect_anomalies_iqr(series: pd.Series) -> int:
    """IQR 方法检测异常值"""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
    return int(((series < lower) | (series > upper)).sum())


def analyze_sensor_data(data_path: str) -> dict:
    """
    分析传感器数据质量

    Args:
        data_path: CSV 或 JSON 文件路径
        期望格式：包含 timestamp 列（毫秒）+ 若干数值通道列
    """
    # 读取数据
    if data_path.endswith(".json"):
        with open(data_path) as f:
            raw = json.load(f)
        df = pd.DataFrame(raw)
    else:
        df = pd.read_csv(data_path)

    if df.empty:
        return {
            "completeness_score": 0.0,
            "anomaly_count": 0,
            "data_gaps": [],
            "channels_analyzed": [],
            "sample_rate_hz": None,
            "error": "数据为空"
        }

    # 识别时间戳列
    timestamp_col = None
    for col in ["timestamp", "time", "ts", "t"]:
        if col in df.columns:
            timestamp_col = col
            break

    channels = [c for c in df.columns if c != timestamp_col and df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]

    # 分析采样率
    sample_rate_hz = None
    data_gaps = []
    gap_count = 0

    if timestamp_col:
        ts = df[timestamp_col].astype(float)
        diffs = ts.diff().dropna()
        if len(diffs) > 0:
            median_interval_ms = float(diffs.median())
            sample_rate_hz = round(1000.0 / median_interval_ms, 2) if median_interval_ms > 0 else None
            data_gaps = _detect_gaps(ts, median_interval_ms)
            gap_count = len(data_gaps)

    # 缺失值统计
    total_cells = len(df) * len(channels) if channels else 1
    missing_cells = df[channels].isnull().sum().sum() if channels else 0
    completeness_ratio = 1.0 - (missing_cells / total_cells)

    # 数据缺口惩罚
    gap_penalty = min(gap_count * 0.05, 0.3)  # 每个缺口扣5分，最多扣30分
    completeness_score = round(max(0.0, (completeness_ratio - gap_penalty) * 100), 2)

    # 异常值检测
    total_anomalies = 0
    for col in channels:
        series = df[col].dropna()
        if len(series) > 10:
            total_anomalies += _detect_anomalies_iqr(series)

    return {
        "completeness_score": completeness_score,
        "anomaly_count": total_anomalies,
        "data_gaps": data_gaps[:10],  # 最多返回 10 个缺口
        "channels_analyzed": channels,
        "sample_rate_hz": sample_rate_hz,
        "total_rows": len(df),
        "missing_cells": int(missing_cells)
    }


def tool_analyze_sensor(data_path: str) -> str:
    try:
        return json.dumps(analyze_sensor_data(data_path), ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})
