"""
脱敏检查评分
============
对视频采样帧执行人脸 + 人体检测，生成原图/打码对比，
嵌入 HTML 报告作为"脱敏效果展示"区块。

检测后端（无需额外依赖，均基于 OpenCV）：
  - 人脸：Haar 级联分类器（内置 haarcascade_frontalface_default.xml）
  - 人体：HOG 行人检测器（cv2.HOGDescriptor）
  - 如果已安装 ultralytics，升级为 YOLOv8 人脸+人体检测（更准确）

评分含义：
  score = 检测到敏感目标的帧比例 * 覆盖面积惩罚权重
  score 越高表示敏感信息越多（需要脱敏处理）
  该维度以"展示"为主，score 不计入综合评分（weight=0）
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .base import BaseMetric, MetricResult, FrameScore, make_status
from .clarity import _find_visual_files, _VIDEO_EXTS, _IMAGE_EXTS

if TYPE_CHECKING:
    from ..config import ScoringConfig


class DesensitizeCheckMetric(BaseMetric):
    NAME = "desensitize_check"
    DISPLAY_NAME = "脱敏检查"
    DEFAULT_WEIGHT = 0.0   # 不计入综合评分，仅展示

    def score(self, session_dir: str, config: "ScoringConfig") -> MetricResult:
        weight = self.get_weight(config)  # 0.0
        try:
            import cv2
        except ImportError:
            return self._skip_result("需要 opencv-python")

        files = _find_visual_files(session_dir)
        video_files = [(p, m) for p, m in files if Path(p).suffix.lower() in _VIDEO_EXTS]
        image_files = [(p, m) for p, m in files if Path(p).suffix.lower() in _IMAGE_EXTS]

        if not video_files and not image_files:
            return self._skip_result("未找到视频或图片文件")

        detector = _build_detector(cv2)
        sample_frames = _extract_sample_frames(video_files, image_files, config, cv2)

        if not sample_frames:
            return self._skip_result("无法读取视频/图片帧")

        samples = []
        total_detections = 0
        frames_with_detection = 0

        for frame_idx, ts_ms, bgr in sample_frames:
            dets, masked_bgr = detector(bgr, cv2)
            total_detections += len(dets)
            if dets:
                frames_with_detection += 1

            orig_b64  = _bgr_to_b64(bgr, cv2)
            mask_b64  = _bgr_to_b64(masked_bgr, cv2)
            samples.append({
                "frame_index":  frame_idx,
                "timestamp_ms": ts_ms,
                "original_b64": orig_b64,
                "masked_b64":   mask_b64,
                "detections":   len(dets),
                "labels":       [d["label"] for d in dets],
            })

        detection_rate = frames_with_detection / max(len(sample_frames), 1)
        # score = 检测率（越高说明敏感信息越多）
        score = round(detection_rate * 100, 1)

        issues = []
        if detection_rate > 0:
            issues.append(
                f"{frames_with_detection}/{len(sample_frames)} 帧检测到敏感目标，"
                f"共 {total_detections} 处，建议进行脱敏处理"
            )

        summary = (
            f"采样 {len(sample_frames)} 帧，{frames_with_detection} 帧含敏感目标，"
            f"共检测到 {total_detections} 处（人脸/人体）"
        )

        return MetricResult(
            name=self.NAME,
            display_name=self.DISPLAY_NAME,
            score=score,
            weight=weight,
            status="warning" if detection_rate > 0 else "good",
            summary=summary,
            issues=issues,
            recommendations=(
                ["建议在上传前通过 preprocess 模块对视频/图片进行脱敏处理"]
                if detection_rate > 0 else []
            ),
            details={
                "samples":           samples,
                "sampled_frames":    len(sample_frames),
                "detected_frames":   frames_with_detection,
                "total_detections":  total_detections,
                "detection_rate":    round(detection_rate, 3),
                "detector_backend":  detector.__name__,
            },
        )


# ─────────────────────────────────────────────────────────────────
# 关键帧提取
# ─────────────────────────────────────────────────────────────────

def _extract_sample_frames(video_files, image_files, config, cv2, n_samples: int = 6):
    """从视频均匀采样 + 图片各取一帧，返回 [(frame_idx, ts_ms, bgr_array), ...]"""
    frames = []
    w = getattr(config, "report_thumbnail_width",  160) * 3
    h = getattr(config, "report_thumbnail_height", 90)  * 3
    w, h = min(w, 640), min(h, 360)

    for fpath, _ in video_files:
        cap = cv2.VideoCapture(fpath)
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
        per_file = max(1, n_samples // max(len(video_files), 1))
        indices = [int(total * i / max(per_file - 1, 1)) for i in range(per_file)]
        indices = list(dict.fromkeys(min(i, total - 1) for i in indices))  # 去重
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                thumb = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                ts_ms = int(idx / fps * 1000)
                frames.append((idx, ts_ms, thumb))
        cap.release()

    for fpath, _ in image_files[:max(1, n_samples - len(frames))]:
        img = cv2.imread(fpath)
        if img is not None:
            thumb = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            frames.append((0, 0, thumb))

    return frames


# ─────────────────────────────────────────────────────────────────
# 检测后端
# ─────────────────────────────────────────────────────────────────

def _build_detector(cv2):
    """返回最优可用检测函数"""
    try:
        from ultralytics import YOLO  # type: ignore
        _yolo_model = YOLO("yolov8n.pt")
        _PERSON_CLS = {0}  # COCO: 0=person

        def _detect_yolo(bgr, cv2):
            results = _yolo_model(bgr, verbose=False)
            dets = []
            masked = bgr.copy()
            for r in results:
                for box, cls in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
                    if int(cls) in _PERSON_CLS:
                        x1, y1, x2, y2 = map(int, box)
                        label = "person"
                        dets.append({"label": label, "box": [x1, y1, x2, y2]})
                        roi = masked[y1:y2, x1:x2]
                        if roi.size > 0:
                            masked[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (51, 51), 0)
            return dets, masked

        _detect_yolo.__name__ = "YOLOv8"
        return _detect_yolo

    except Exception:
        pass

    # OpenCV Haar + HOG fallback
    _face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    _hog = cv2.HOGDescriptor()
    _hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def _detect_opencv(bgr, cv2):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        masked = bgr.copy()
        dets = []

        # 人脸检测
        faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
        for (x, y, w, h) in (faces if len(faces) else []):
            dets.append({"label": "face", "box": [int(x), int(y), int(x+w), int(y+h)]})
            roi = masked[y:y+h, x:x+w]
            if roi.size > 0:
                masked[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (51, 51), 0)

        # 人体检测（HOG）
        rects, weights = _hog.detectMultiScale(bgr, winStride=(8, 8), padding=(4, 4), scale=1.05)
        for i, (x, y, w, h) in enumerate(rects):
            conf = float(weights[i]) if i < len(weights) else 0.5
            if conf > 0.3:
                dets.append({"label": "person", "box": [int(x), int(y), int(x+w), int(y+h)]})
                roi = masked[y:y+h, x:x+w]
                if roi.size > 0:
                    masked[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (51, 51), 0)

        return dets, masked

    _detect_opencv.__name__ = "Haar+HOG"
    return _detect_opencv


def _bgr_to_b64(bgr, cv2, quality: int = 75) -> str:
    _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii")
