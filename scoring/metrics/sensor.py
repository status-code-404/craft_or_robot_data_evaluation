"""传感器质量评分（IMU/GPS）"""
from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np
from .base import BaseMetric, MetricResult, FrameScore, make_status
if TYPE_CHECKING:
    from ..config import ScoringConfig

_SENSOR_MODALITIES = {"imu", "gps", "ft", "scan"}
_SENSOR_EXTS = {".csv", ".json"}


class SensorMetric(BaseMetric):
    NAME = "sensor"
    DISPLAY_NAME = "传感器质量"
    DEFAULT_WEIGHT = 0.15

    def score(self, session_dir: str, config: "ScoringConfig") -> MetricResult:
        weight = self.get_weight(config)
        try:
            import pandas as pd
        except ImportError:
            return self._skip_result("需要 pandas")

        files = _find_sensor_files(session_dir)
        if not files:
            return self._skip_result("未找到传感器数据（imu/gps/ft 模态）")

        all_frame_scores: list[FrameScore] = []
        file_results: list[dict] = []
        total_completeness = total_regularity = total_anomaly_free = 0.0
        n_files = 0

        for fpath in files:
            result = _score_single_sensor(fpath, config, pd)
            if result is None:
                continue
            c, r, a, fscores, fdet = result
            total_completeness += c
            total_regularity   += r
            total_anomaly_free += a
            all_frame_scores.extend(fscores)
            file_results.append(fdet)
            n_files += 1

        if n_files == 0:
            return self._skip_result("所有传感器文件无法解析")

        completeness = total_completeness / n_files
        regularity   = total_regularity   / n_files
        anomaly_free = total_anomaly_free  / n_files
        score = round((completeness * 0.4 + regularity * 0.3 + anomaly_free * 0.3) * 100, 1)

        issues, recs = [], []
        if completeness < 0.8:
            issues.append(f"传感器数据缺失率高（完整率 {completeness*100:.0f}%）")
            recs.append("检查传感器采集程序是否有丢包，确保 USB/串口带宽充足")
        if regularity < 0.8:
            issues.append("传感器采样频率不稳定（存在时间戳缺口）")
            recs.append("使用硬件触发或时间同步模块保证采样规律性")
        if anomaly_free < 0.8:
            issues.append("传感器数据存在较多异常值")
            recs.append("检查传感器安装是否稳固，排除电磁干扰")

        summary = (
            f"传感器质量 {score} 分 | "
            f"完整率={completeness*100:.0f}%  "
            f"规律性={regularity*100:.0f}%  "
            f"异常值率={((1-anomaly_free)*100):.0f}%"
        )
        return MetricResult(
            name=self.NAME, display_name=self.DISPLAY_NAME,
            score=score, weight=weight, status=make_status(score),
            summary=summary, frame_scores=all_frame_scores,
            issues=issues, recommendations=recs,
            details={
                "files_analyzed": file_results,
                "completeness":   round(completeness, 3),
                "regularity":     round(regularity, 3),
                "anomaly_free":   round(anomaly_free, 3),
            },
        )


def _find_sensor_files(session_dir: str) -> list[str]:
    result = []
    for entry in sorted(Path(session_dir).iterdir()):
        if not entry.is_file() or entry.suffix.lower() not in _SENSOR_EXTS:
            continue
        # 标准命名：检查模态
        from upload.standards import parse_filename
        parsed = parse_filename(entry.name)
        if parsed and parsed["modality"] in _SENSOR_MODALITIES:
            result.append(str(entry))
        elif any(kw in entry.name.lower() for kw in ("imu", "gps", "sensor")):
            result.append(str(entry))
    return result


def _score_single_sensor(fpath, config, pd):
    """返回 (completeness, regularity, anomaly_free, frame_scores, detail) 或 None"""
    try:
        df = pd.read_csv(fpath) if fpath.endswith(".csv") else pd.read_json(fpath)
    except Exception:
        return None
    if df.empty:
        return None

    # 找时间戳列
    ts_col = next((c for c in df.columns if "timestamp" in c.lower() or c.lower() == "t"), None)

    # 完整率：非 NaN 行占比
    completeness = 1.0 - float(df.isnull().any(axis=1).mean())

    # 规律性：时间戳间隔稳定性
    regularity = 1.0
    if ts_col and len(df) > 2:
        ts = df[ts_col].dropna().values.astype(float)
        diffs = np.diff(ts)
        diffs = diffs[diffs > 0]
        if len(diffs) > 1:
            gap_threshold = config.sensor_gap_threshold_ms
            gap_count = int(np.sum(diffs > gap_threshold))
            gap_ratio = gap_count / len(diffs)
            cv = float(np.std(diffs) / (np.mean(diffs) + 1e-9))
            regularity = max(0.0, 1.0 - gap_ratio * 0.6 - min(cv, 1.0) * 0.4)

    # 异常值：IQR 法
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if ts_col in numeric_cols:
        numeric_cols.remove(ts_col)
    anomaly_free = 1.0
    if numeric_cols:
        total_vals = len(df) * len(numeric_cols)
        anomaly_count = 0
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 4:
                continue
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            sigma = config.sensor_anomaly_sigma
            anomaly_count += int(((series < q1 - sigma * iqr) | (series > q3 + sigma * iqr)).sum())
        anomaly_free = max(0.0, 1.0 - anomaly_count / max(total_vals, 1))

    # 帧级评分：每行一个分数
    window = max(1, len(df) // 200)  # 最多 200 个点
    frame_scores = []
    for i in range(0, len(df), window):
        chunk = df.iloc[i:i+window]
        nan_ratio = float(chunk.isnull().any(axis=1).mean())
        sc = round((1.0 - nan_ratio) * 100, 1)
        ts_val = 0
        if ts_col and ts_col in chunk.columns:
            try:
                ts_val = int(chunk[ts_col].iloc[0])
            except Exception:
                pass
        frame_scores.append(FrameScore(
            frame_index=i, timestamp_ms=ts_val, score=sc,
            issues=["数据缺失"] if nan_ratio > 0.1 else [],
        ))

    sample_rate = 0.0
    if ts_col and len(df) > 2:
        ts = df[ts_col].dropna().values.astype(float)
        duration = (ts[-1] - ts[0]) / 1000.0
        sample_rate = round(len(df) / max(duration, 1e-3), 1)

    return completeness, regularity, anomaly_free, frame_scores, {
        "file":          Path(fpath).name,
        "rows":          len(df),
        "columns":       list(df.columns),
        "sample_rate_hz": sample_rate,
    }
