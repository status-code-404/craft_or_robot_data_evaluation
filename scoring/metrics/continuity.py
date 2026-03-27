"""
动作连贯度评分
==============
通过光流分析（视频）或位移量分析（轨迹）检测动作是否连贯。

视频路线：Farneback 密集光流 → 帧间 flow magnitude 均值 → 突变检测
轨迹路线：逐行计算位移 → 检测超阈值突变
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .base import BaseMetric, MetricResult, FrameScore, make_status
from .clarity import _find_visual_files, _VIDEO_EXTS

if TYPE_CHECKING:
    from ..config import ScoringConfig

_TRAJ_EXTS = {".csv", ".txt", ".tum", ".kitti"}


class ContinuityMetric(BaseMetric):
    """
    动作连贯度评分。

    视频：相邻帧光流 magnitude 的标准差 → 异常帧检测
    轨迹：相邻位置帧间距离 → 突变帧检测
    """

    NAME = "continuity"
    DISPLAY_NAME = "动作连贯度"
    DEFAULT_WEIGHT = 0.20

    def score(self, session_dir: str, config: "ScoringConfig") -> MetricResult:
        weight = self.get_weight(config)
        try:
            import cv2
        except ImportError:
            return self._skip_result("需要 opencv-python")

        # 优先从视频计算，其次从轨迹
        video_files = [(p, m) for p, m in _find_visual_files(session_dir) if Path(p).suffix.lower() in _VIDEO_EXTS]
        traj_files  = _find_traj_files(session_dir)

        if not video_files and not traj_files:
            return self._skip_result("未找到视频或轨迹文件")

        all_frame_scores: list[FrameScore] = []
        anomaly_count = 0
        total_frames = 0

        for fpath, _ in video_files:
            fscores, n_anomaly, n_total = _score_video_continuity(fpath, config, cv2)
            all_frame_scores.extend(fscores)
            anomaly_count += n_anomaly
            total_frames  += n_total

        for fpath in traj_files:
            fscores, n_anomaly, n_total = _score_traj_continuity(fpath, config)
            all_frame_scores.extend(fscores)
            anomaly_count += n_anomaly
            total_frames  += n_total

        if not all_frame_scores:
            return self._skip_result("无法读取任何文件")

        valid_scores = [f.score for f in all_frame_scores if f.score >= 0]
        mean_score = float(np.mean(valid_scores)) if valid_scores else 0.0
        anomaly_ratio = anomaly_count / total_frames if total_frames else 0.0

        issues = []
        recommendations = []
        if anomaly_ratio > 0.1:
            issues.append(f"{anomaly_count} 帧（{anomaly_ratio*100:.0f}%）存在动作突变")
            recommendations.append("检查运动控制器是否有抖动，或适当增加平滑滤波")
        elif anomaly_ratio > 0.05:
            issues.append(f"存在少量动作突变（{anomaly_count} 帧）")

        summary = (
            f"动作连贯性 {mean_score:.1f} 分，"
            f"分析 {total_frames} 帧，"
            f"突变帧 {anomaly_count} 帧（{anomaly_ratio*100:.0f}%）"
        )

        return MetricResult(
            name=self.NAME,
            display_name=self.DISPLAY_NAME,
            score=round(mean_score, 1),
            weight=weight,
            status=make_status(mean_score),
            summary=summary,
            frame_scores=all_frame_scores,
            issues=issues,
            recommendations=recommendations,
            details={
                "total_frames":   total_frames,
                "anomaly_count":  anomaly_count,
                "anomaly_ratio":  round(anomaly_ratio, 3),
                "jump_threshold": config.continuity_jump_threshold,
            },
        )


def _find_traj_files(session_dir: str) -> list[str]:
    result = []
    for entry in sorted(Path(session_dir).iterdir()):
        if entry.is_file() and entry.suffix.lower() in _TRAJ_EXTS:
            # 简单过滤：文件名含 traj 的才处理
            if "traj" in entry.name.lower() or "trajectory" in entry.name.lower():
                result.append(str(entry))
    return result


def _score_video_continuity(
    fpath: str, config: "ScoringConfig", cv2
) -> tuple[list[FrameScore], int, int]:
    """光流法计算视频连贯度，返回 (frame_scores, anomaly_count, total_frames)"""
    cap = cv2.VideoCapture(fpath)
    if not cap.isOpened():
        return [], 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ret, prev = cap.read()
    if not ret:
        cap.release()
        return [], 0, 0

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    frame_scores: list[FrameScore] = []
    flow_mags: list[float] = []

    frame_idx = 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                             0.5, 3, 15, 3, 5, 1.2, 0)
        mag = float(np.mean(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)))
        flow_mags.append(mag)
        prev_gray = gray
        frame_idx += 1

    cap.release()

    if not flow_mags:
        return [], 0, 0

    score_arr, anomaly_count = _score_motion_continuity(
        flow_mags, config.continuity_jump_threshold
    )
    frame_scores = [
        FrameScore(
            frame_index=i + 1,
            timestamp_ms=int((i + 1) / fps * 1000),
            score=float(score_arr[i]),
            issues=["动作突变"] if score_arr[i] < 40 else [],
        )
        for i in range(len(score_arr))
    ]
    return frame_scores, anomaly_count, len(flow_mags)


def _score_motion_continuity(
    flow_mags: list[float], jump_threshold: float
) -> tuple[list[float], int]:
    """
    将光流 magnitude 序列转为帧级连贯度分数。

    判断逻辑：
      - 计算相邻帧的 magnitude 差值
      - 超过 jump_threshold 的为异常帧，得分=0
      - 其余帧：score = 100 - clamp(mag/threshold*50, 0, 100)
    """
    if not flow_mags:
        return [], 0

    arr = np.array(flow_mags, dtype=float)
    diffs = np.abs(np.diff(arr, prepend=arr[0]))
    anomaly_count = int(np.sum(diffs > jump_threshold))

    scores = []
    for mag, diff in zip(arr, diffs):
        if diff > jump_threshold:
            scores.append(0.0)
        else:
            s = max(0.0, 100.0 - mag / max(jump_threshold, 1.0) * 50.0)
            scores.append(round(s, 1))

    return scores, anomaly_count


def _score_traj_continuity(
    fpath: str, config: "ScoringConfig"
) -> tuple[list[FrameScore], int, int]:
    """对 CSV 轨迹文件计算连贯度"""
    try:
        import pandas as pd
    except ImportError:
        return [], 0, 0

    try:
        df = pd.read_csv(fpath)
    except Exception:
        return [], 0, 0

    # 找 x/y/z 列
    pos_cols = [c for c in df.columns if c.lower() in ("x", "y", "z", "tx", "ty", "tz")]
    if len(pos_cols) < 2:
        return [], 0, 0

    positions = df[pos_cols[:3]].dropna().values
    if len(positions) < 2:
        return [], 0, 0

    dists = np.sqrt(np.sum(np.diff(positions, axis=0)**2, axis=1))
    median_dist = float(np.median(dists))
    threshold = max(config.continuity_jump_threshold * 0.01, median_dist * 5)

    anomaly_count = int(np.sum(dists > threshold))
    scores: list[FrameScore] = []
    for i, d in enumerate(dists):
        sc = 0.0 if d > threshold else max(0.0, 100.0 - d / max(threshold, 1e-9) * 100.0)
        scores.append(FrameScore(
            frame_index=i,
            timestamp_ms=i * 100,
            score=round(sc, 1),
            issues=["位置突变"] if d > threshold else [],
        ))

    return scores, anomaly_count, len(dists)
