"""
步态评分（MediaPipe Pose 优先，自动降级到 OpenCV HOG）
=====================================================
优先级：
  1. MediaPipe Pose — 骨骼关键点 + FFT 周期性（精度最高）
  2. OpenCV HOG 行人检测 — 检测人体包围盒 + 重心垂直位移 FFT（Python 3.8 兼容）

两种模式输出格式一致，评分含义相同。
"""
from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np
from .base import BaseMetric, MetricResult, FrameScore, make_status
from .clarity import _find_visual_files, _VIDEO_EXTS
if TYPE_CHECKING:
    from ..config import ScoringConfig


class GaitMetric(BaseMetric):
    NAME = "gait"
    DISPLAY_NAME = "步态评分"
    DEFAULT_WEIGHT = 0.10

    def score(self, session_dir: str, config: "ScoringConfig") -> MetricResult:
        weight = self.get_weight(config)
        try:
            import cv2
        except ImportError:
            return self._skip_result("需要 opencv-python")

        video_files = [
            (p, m) for p, m in _find_visual_files(session_dir)
            if Path(p).suffix.lower() in _VIDEO_EXTS
        ]
        if not video_files:
            return self._skip_result("未找到视频文件")

        # 选择后端：先尝试 MediaPipe，不可用则用 OpenCV HOG
        backend, backend_name = _choose_backend(config)

        all_frame_scores: list[FrameScore] = []
        detected_count = total_count = 0
        all_conf: list[float] = []
        periodicity_scores: list[float] = []

        for fpath, _ in video_files:
            fscores, det, tot, period, conf_list = backend(fpath, config, cv2)
            all_frame_scores.extend(fscores)
            detected_count += det
            total_count    += tot
            if period >= 0:
                periodicity_scores.append(period)
            all_conf.extend(conf_list)

        if total_count == 0:
            return self._skip_result("视频文件无法读取")

        detection_rate = detected_count / total_count if total_count else 0.0
        if detection_rate < 0.05:
            return self._skip_result(
                f"视频中未检测到人体（检测率 {detection_rate*100:.0f}%，后端: {backend_name}）"
            )

        avg_period = float(np.mean(periodicity_scores)) if periodicity_scores else 0.0
        avg_conf   = float(np.mean(all_conf)) if all_conf else 0.0
        gait_score = round(detection_rate * 30 + avg_period * 50 + avg_conf * 20, 1)
        gait_score = min(100.0, gait_score)

        issues, recs = [], []
        if detection_rate < 0.5:
            issues.append(f"仅 {detection_rate*100:.0f}% 的帧检测到人体，步态分析不充分")
        if avg_period < 0.3:
            issues.append("步态周期性不足，运动可能不规律")
            recs.append("确保拍摄角度清晰展示腿部动作，避免大幅遮挡")

        summary = (
            f"步态评分 {gait_score:.1f} 分 [{backend_name}] | "
            f"人体检测率={detection_rate*100:.0f}%  "
            f"步态周期性={avg_period*100:.0f}%  "
            f"置信度={avg_conf*100:.0f}%"
        )
        return MetricResult(
            name=self.NAME, display_name=self.DISPLAY_NAME,
            score=gait_score, weight=weight, status=make_status(gait_score),
            summary=summary, frame_scores=all_frame_scores,
            issues=issues, recommendations=recs,
            details={
                "backend":          backend_name,
                "detection_rate":   round(detection_rate, 3),
                "avg_periodicity":  round(avg_period, 3),
                "avg_confidence":   round(avg_conf, 3),
                "total_frames":     total_count,
                "detected_frames":  detected_count,
            },
        )


# ─────────────────────────────────────────────────────────────────
# 后端选择
# ─────────────────────────────────────────────────────────────────

def _choose_backend(config):
    """
    返回 (backend_fn, backend_name)。
    优先 MediaPipe，失败则降级 OpenCV HOG。
    """
    try:
        import mediapipe as mp  # noqa: F401
        # 验证 solutions.pose 可用（Python 3.8 上某些版本的 mediapipe 其他模块会报错）
        _ = mp.solutions.pose.Pose
        return _score_gait_mediapipe, "MediaPipe Pose"
    except Exception:
        return _score_gait_hog, "OpenCV HOG"


# ─────────────────────────────────────────────────────────────────
# 后端 1：MediaPipe Pose
# ─────────────────────────────────────────────────────────────────

def _score_gait_mediapipe(fpath, config, cv2):
    """MediaPipe Pose 骨骼关键点步态分析"""
    import mediapipe as mp

    cap = cv2.VideoCapture(fpath)
    if not cap.isOpened():
        return [], 0, 0, -1.0, []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_interval = max(1, int(fps / config.gait_sample_fps))

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        min_detection_confidence=config.gait_confidence_threshold,
        min_tracking_confidence=config.gait_confidence_threshold,
    )

    hip_y_series: list[float] = []
    frame_scores: list[FrameScore] = []
    detected = total = 0
    conf_list: list[float] = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_interval != 0:
            frame_idx += 1
            continue
        total += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        sc = 0.0
        if result.pose_landmarks:
            detected += 1
            lm = result.pose_landmarks.landmark
            conf = float(lm[mp.solutions.pose.PoseLandmark.LEFT_HIP].visibility)
            conf_list.append(conf)
            hip_y_series.append(lm[mp.solutions.pose.PoseLandmark.LEFT_HIP].y)
            sc = conf * 100
        frame_scores.append(FrameScore(
            frame_index=frame_idx,
            timestamp_ms=int(frame_idx / fps * 1000),
            score=round(sc, 1),
            issues=[] if sc > 40 else ["未检测到人体或置信度低"],
        ))
        frame_idx += 1

    cap.release()
    pose.close()

    periodicity = _calc_periodicity(hip_y_series)
    return frame_scores, detected, total, periodicity, conf_list


# ─────────────────────────────────────────────────────────────────
# 后端 2：OpenCV HOG 行人检测（Python 3.8 兼容降级）
# ─────────────────────────────────────────────────────────────────

def _score_gait_hog(fpath, config, cv2):
    """
    OpenCV HOG 行人检测步态分析。
    跟踪人体包围盒重心的垂直位移序列，用 FFT 分析步态周期性。
    """
    cap = cv2.VideoCapture(fpath)
    if not cap.isOpened():
        return [], 0, 0, -1.0, []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_interval = max(1, int(fps / config.gait_sample_fps))

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    center_y_series: list[float] = []
    frame_scores: list[FrameScore] = []
    detected = total = 0
    conf_list: list[float] = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_interval != 0:
            frame_idx += 1
            continue
        total += 1

        # 缩小图像加速检测
        scale = 0.5
        small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        rects, weights = hog.detectMultiScale(
            small, winStride=(8, 8), padding=(4, 4), scale=1.05
        )

        sc = 0.0
        if len(rects) > 0:
            detected += 1
            # 取置信度最高的检测框
            best_idx = int(np.argmax(weights)) if len(weights) > 0 else 0
            x, y, w, h = rects[best_idx]
            # 重心 Y（归一化到 0-1）
            cy = (y + h / 2) / small.shape[0]
            center_y_series.append(cy)
            conf = float(min(1.0, weights[best_idx] if len(weights) > 0 else 0.5))
            conf_list.append(conf)
            sc = conf * 100
        frame_scores.append(FrameScore(
            frame_index=frame_idx,
            timestamp_ms=int(frame_idx / fps * 1000),
            score=round(sc, 1),
            issues=[] if sc > 20 else ["未检测到人体"],
        ))
        frame_idx += 1

    cap.release()

    periodicity = _calc_periodicity(center_y_series)
    return frame_scores, detected, total, periodicity, conf_list


# ─────────────────────────────────────────────────────────────────
# FFT 周期性分析（共用）
# ─────────────────────────────────────────────────────────────────

def _calc_periodicity(series: list[float]) -> float:
    """FFT 分析步态周期性（0-1）"""
    if len(series) < 10:
        return 0.0
    arr = np.array(series) - np.mean(series)
    fft = np.abs(np.fft.rfft(arr))
    if fft.sum() < 1e-9:
        return 0.0
    total_power = float(np.sum(fft[1:]) ** 2)
    gait_range = slice(1, max(2, len(fft) // 4))
    gait_power = float(np.sum(fft[gait_range]) ** 2)
    return min(1.0, gait_power / max(total_power, 1e-9))
