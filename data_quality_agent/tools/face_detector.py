"""
人脸检测工具
使用 OpenCV DNN（基于 SSD + ResNet）进行人脸检测
相比 Haar Cascade 精度更高、误报更少
"""
import cv2
import numpy as np
import json
import os
from typing import List, Tuple

# DNN 模型路径（需提前下载 OpenCV face detection 模型）
_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
_PROTO = os.path.join(_MODEL_DIR, "deploy.prototxt")
_WEIGHTS = os.path.join(_MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")

_net = None

def _load_net():
    global _net
    if _net is None:
        if os.path.exists(_PROTO) and os.path.exists(_WEIGHTS):
            _net = cv2.dnn.readNetFromCaffe(_PROTO, _WEIGHTS)
        else:
            # fallback: Haar Cascade
            _net = "haar"
    return _net


def _detect_faces_dnn(frame: np.ndarray, net, conf_threshold: float = 0.5) -> List[float]:
    """返回该帧所有人脸的最高置信度列表"""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                  (104.0, 177.0, 123.0), swapRB=False)
    net.setInput(blob)
    detections = net.forward()

    confidences = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf > conf_threshold:
            confidences.append(conf)
    return confidences


def _detect_faces_haar(frame: np.ndarray) -> List[float]:
    """Haar Cascade fallback"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    return [0.75] * len(faces)  # Haar 不提供置信度，给固定值


def detect_faces_in_video(video_path: str, sample_rate: int = 10) -> dict:
    """
    逐帧检测人脸，返回检测结果

    Args:
        video_path: 视频路径
        sample_rate: 每 N 帧采样一次
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    net = _load_net()

    face_timestamps = []  # 每段连续出现人脸的时间区间
    in_segment = False
    seg_start = 0.0
    max_conf_in_seg = 0.0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = frame_idx / fps

        if frame_idx % sample_rate == 0:
            if net == "haar":
                confs = _detect_faces_haar(frame)
            else:
                confs = _detect_faces_dnn(frame, net)

            has_face = len(confs) > 0
            max_conf = max(confs) if confs else 0.0

            if has_face and not in_segment:
                in_segment = True
                seg_start = current_time
                max_conf_in_seg = max_conf
            elif has_face and in_segment:
                max_conf_in_seg = max(max_conf_in_seg, max_conf)
            elif not has_face and in_segment:
                face_timestamps.append({
                    "start_sec": round(seg_start, 2),
                    "end_sec": round(current_time, 2),
                    "confidence": round(max_conf_in_seg, 3)
                })
                in_segment = False

        frame_idx += 1

    # 收尾
    if in_segment:
        face_timestamps.append({
            "start_sec": round(seg_start, 2),
            "end_sec": round(frame_idx / fps, 2),
            "confidence": round(max_conf_in_seg, 3)
        })

    cap.release()

    detected = len(face_timestamps) > 0
    overall_conf = max((s["confidence"] for s in face_timestamps), default=0.0)

    return {
        "detected": detected,
        "count": len(face_timestamps),
        "confidence": round(overall_conf, 3),
        "timestamps": face_timestamps
    }


def tool_detect_faces(video_path: str) -> str:
    try:
        return json.dumps(detect_faces_in_video(video_path), ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})
