"""
视频质量分析工具
- 清晰度：基于拉普拉斯方差（Laplacian variance）
- 动作连贯性：基于光流（Farneback Optical Flow）帧间差异
"""
import cv2
import numpy as np
import json
from dataclasses import dataclass, asdict
from typing import Tuple


@dataclass
class VideoQualityMetrics:
    clarity_score: float
    motion_continuity_score: float
    resolution: str
    fps: float
    duration_seconds: float
    total_frames: int
    blurry_frame_ratio: float
    motion_anomaly_count: int


def _laplacian_variance(frame_gray: np.ndarray) -> float:
    """拉普拉斯方差越大 = 越清晰"""
    return cv2.Laplacian(frame_gray, cv2.CV_64F).var()


def _score_clarity(lap_vars: list[float], blur_threshold: float = 100.0) -> Tuple[float, float]:
    """
    将拉普拉斯方差列表转换为清晰度评分 [0,100]
    blur_threshold: 低于此值视为模糊帧
    """
    if not lap_vars:
        return 0.0, 1.0

    arr = np.array(lap_vars)
    blurry_ratio = float(np.mean(arr < blur_threshold))

    # 使用中位数（更鲁棒，不受极端值影响）
    median_var = float(np.median(arr))

    # 映射到 [0, 100]：median_var=0 → 0分，median_var=500+ → 100分
    raw_score = min(median_var / 5.0, 100.0)

    # 模糊帧惩罚
    score = raw_score * (1 - blurry_ratio * 0.5)
    return round(score, 2), round(blurry_ratio, 4)


def _score_motion_continuity(flow_mags: list[float]) -> Tuple[float, int]:
    """
    分析光流幅度的帧间变化，评估运动连贯性
    突变（相邻帧差异超过 3σ）= 不连贯
    """
    if len(flow_mags) < 2:
        return 100.0, 0

    arr = np.array(flow_mags)
    diffs = np.abs(np.diff(arr))
    mean, std = diffs.mean(), diffs.std()

    # 异常帧：差异超过均值 + 3σ
    threshold = mean + 3 * std
    anomaly_count = int(np.sum(diffs > threshold))

    anomaly_ratio = anomaly_count / len(diffs) if diffs.size > 0 else 0
    score = max(0.0, 100.0 * (1 - anomaly_ratio * 3))  # 每1%异常扣3分
    return round(min(score, 100.0), 2), anomaly_count


def analyze_video(video_path: str, sample_rate: int = 5) -> dict:
    """
    分析视频质量

    Args:
        video_path: 视频文件路径
        sample_rate: 每 N 帧采样一次（加速处理）

    Returns:
        dict，符合 VideoQualityResult schema
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_seconds = total_frames / fps

    lap_vars = []
    flow_mags = []
    prev_gray = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_rate == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            lap_vars.append(_laplacian_variance(gray))

            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                mag = float(np.mean(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)))
                flow_mags.append(mag)

            prev_gray = gray

        frame_idx += 1

    cap.release()

    clarity_score, blurry_ratio = _score_clarity(lap_vars)
    motion_score, anomaly_count = _score_motion_continuity(flow_mags)

    return asdict(VideoQualityMetrics(
        clarity_score=clarity_score,
        motion_continuity_score=motion_score,
        resolution=f"{width}x{height}",
        fps=round(fps, 2),
        duration_seconds=round(duration_seconds, 2),
        total_frames=total_frames,
        blurry_frame_ratio=blurry_ratio,
        motion_anomaly_count=anomaly_count,
    ))


# 供 Claude 工具调用的包装函数
def tool_analyze_video(video_path: str) -> str:
    """Tool wrapper: 返回 JSON 字符串"""
    try:
        result = analyze_video(video_path)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})
