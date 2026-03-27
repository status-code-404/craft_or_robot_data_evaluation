"""
步态检测工具（实验性）
基于 MediaPipe Pose 姿态估计 + 步态运动学特征分析

方法：
  1. 每帧提取关键点（髋、膝、踝）
  2. 分析时序上的关节角度周期性 → 步态特征
  3. 检测"行走"模式（周期性腿部摆动）

局限性：
  - 仅能检测正面/侧面行走，俯视角度效果差
  - 机器人数据中人类可能部分遮挡，误报率较高
  - 建议将置信度 < 0.6 的结果标记为"可疑"而非"确认"
"""
import json
import numpy as np
import cv2
from typing import List, Optional


def _analyze_gait_from_keypoints(keypoint_sequence: list) -> dict:
    """
    分析关键点序列，判断是否存在步态

    keypoint_sequence: List of dicts, 每帧包含
      {"left_hip_y", "right_hip_y", "left_knee_y", "right_knee_y",
       "left_ankle_y", "right_ankle_y", "visibility"}
    """
    if len(keypoint_sequence) < 15:  # 需要足够帧数
        return {"detected": False, "confidence": 0.0, "reason": "帧数不足"}

    # 提取踝关节 Y 坐标序列（步行时会产生周期性垂直运动）
    try:
        left_ankle_y = np.array([kp.get("left_ankle_y", 0) for kp in keypoint_sequence])
        right_ankle_y = np.array([kp.get("right_ankle_y", 0) for kp in keypoint_sequence])
        visibility = np.array([kp.get("visibility", 0) for kp in keypoint_sequence])
    except Exception:
        return {"detected": False, "confidence": 0.0}

    # 过滤低可见度帧
    valid_mask = visibility > 0.5
    if valid_mask.sum() < 10:
        return {"detected": False, "confidence": 0.0, "reason": "关键点可见度不足"}

    # FFT 分析踝关节运动周期性
    # 步行频率通常 0.5~2.5 Hz（对应 fps=10 下的 2~10 帧/周期）
    def _periodicity_score(signal: np.ndarray) -> float:
        if signal.std() < 1e-4:
            return 0.0
        signal = signal - signal.mean()
        fft = np.abs(np.fft.rfft(signal))
        freqs = np.fft.rfftfreq(len(signal), d=1.0 / 10)  # 假设 10fps 采样

        # 步行频率范围 0.5~2.5 Hz
        walk_mask = (freqs >= 0.5) & (freqs <= 2.5)
        total_power = fft.sum() + 1e-8
        walk_power = fft[walk_mask].sum()
        return float(walk_power / total_power)

    left_score = _periodicity_score(left_ankle_y[valid_mask])
    right_score = _periodicity_score(right_ankle_y[valid_mask])
    periodicity = (left_score + right_score) / 2

    # 还需检查左右脚是否交替（步行特征）
    alternating_score = 0.0
    if left_ankle_y.std() > 0 and right_ankle_y.std() > 0:
        correlation = np.corrcoef(
            left_ankle_y[valid_mask], right_ankle_y[valid_mask]
        )[0, 1]
        # 步行时左右踝负相关（一高一低）
        alternating_score = float(max(0, -correlation))

    confidence = (periodicity * 0.6 + alternating_score * 0.4)
    detected = confidence > 0.45  # 步态检测阈值（较保守）

    return {
        "detected": detected,
        "confidence": round(confidence, 3),
        "periodicity_score": round(periodicity, 3),
        "alternating_score": round(alternating_score, 3),
    }


def detect_gait_in_video(video_path: str, sample_rate: int = 3) -> dict:
    """
    使用 MediaPipe Pose 检测视频中的人类步态

    sample_rate: 每 N 帧分析一次（步态检测可以低帧率，节省算力）
    """
    try:
        import mediapipe as mp
    except ImportError:
        return {
            "detected": False,
            "confidence": 0.0,
            "timestamps": [],
            "note": "未安装 mediapipe，步态检测跳过。安装: pip install mediapipe"
        }

    mp_pose = mp.solutions.pose
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    keypoint_buffer = []  # 滑动窗口缓冲区
    gait_segments = []
    in_gait = False
    seg_start = 0.0
    frame_idx = 0

    WINDOW_SIZE = 60   # 分析窗口：60帧（2秒@30fps）
    STEP_SIZE = 15     # 滑动步长

    all_keypoints = []  # 全部关键点序列

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_rate == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb)

                if results.pose_landmarks:
                    lm = results.pose_landmarks.landmark
                    # MediaPipe landmark 索引
                    # 23=左髋, 24=右髋, 25=左膝, 26=右膝, 27=左踝, 28=右踝
                    kp = {
                        "left_hip_y": lm[23].y,
                        "right_hip_y": lm[24].y,
                        "left_knee_y": lm[25].y,
                        "right_knee_y": lm[26].y,
                        "left_ankle_y": lm[27].y,
                        "right_ankle_y": lm[28].y,
                        "visibility": min(lm[27].visibility, lm[28].visibility),
                        "time_sec": frame_idx / fps
                    }
                    all_keypoints.append(kp)
                else:
                    all_keypoints.append({"visibility": 0.0, "time_sec": frame_idx / fps})

            frame_idx += 1

    cap.release()

    # 滑动窗口分析
    final_segments = []
    for i in range(0, len(all_keypoints) - WINDOW_SIZE, STEP_SIZE):
        window = all_keypoints[i: i + WINDOW_SIZE]
        result = _analyze_gait_from_keypoints(window)

        if result["detected"]:
            t_start = window[0].get("time_sec", 0)
            t_end = window[-1].get("time_sec", 0)
            final_segments.append({
                "start_sec": round(t_start, 2),
                "end_sec": round(t_end, 2),
                "confidence": result["confidence"]
            })

    # 合并相邻片段
    merged = []
    for seg in final_segments:
        if merged and seg["start_sec"] - merged[-1]["end_sec"] < 2.0:
            merged[-1]["end_sec"] = seg["end_sec"]
            merged[-1]["confidence"] = max(merged[-1]["confidence"], seg["confidence"])
        else:
            merged.append(dict(seg))

    detected = len(merged) > 0
    overall_conf = max((s["confidence"] for s in merged), default=0.0)

    return {
        "detected": detected,
        "confidence": round(overall_conf, 3),
        "timestamps": merged,
        "note": "基于姿态估计的步态检测，实验性功能（置信度<0.6时建议人工复查）"
    }


def tool_detect_gait(video_path: str) -> str:
    try:
        return json.dumps(detect_gait_in_video(video_path), ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})
