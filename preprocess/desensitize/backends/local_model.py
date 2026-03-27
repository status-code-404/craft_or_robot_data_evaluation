"""
本地模型后端（默认）
====================
优先使用 ultralytics YOLOv8，失败时 fallback 到 OpenCV DNN（YOLOv3）。

模型自动下载逻辑：
  1. model_path 非空 → 直接加载指定路径
  2. model_path 为空，model_url 非空 → 下载到 ~/.cache/preprocess/models/
  3. model_path 为空，model_url 为空 → ultralytics 自动下载 yolov8n.pt

目标类别映射（COCO 类别 ID → 脱敏标签）：
  0  → person（人体，含人脸区域）
  2  → car（车辆，用于车牌推断区域）

专用人脸检测：
  若 "face" 在 targets 中，优先尝试加载人脸专用模型（yolov8n-face.pt）。
  该模型可从 https://github.com/akanametov/yolov8-face 获取。
  若不存在则退回到通用模型的 person 类别作为近似替代。

使用示例：
    from preprocess.config import LocalModelConfig
    from preprocess.desensitize.backends.local_model import LocalModelBackend

    backend = LocalModelBackend(
        targets=["face", "license_plate"],
        config=LocalModelConfig(device="cpu", confidence=0.5),
    )
    import cv2
    img = cv2.imread("photo.jpg")
    detections = backend.detect_image(img)
    for d in detections:
        print(d.label, d.confidence, d.bbox)
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..base import Detection, DesensitizeBackend

if TYPE_CHECKING:
    from ...config import LocalModelConfig


# ─────────────────────────────────────────────────────────────────
# 常量
# ─────────────────────────────────────────────────────────────────

CACHE_DIR = Path.home() / ".cache" / "preprocess" / "models"

# COCO 类别 → 脱敏标签映射
COCO_LABEL_MAP: dict[int, str] = {
    0: "person",           # 含人脸区域（近似替代）
    2: "car",              # 车辆（用于车牌区域推断）
    7: "truck",
}

# YOLOv8 默认模型（ultralytics 自动下载）
DEFAULT_YOLO_MODEL = "yolov8n.pt"

# 人脸专用模型（如果存在则优先使用）
FACE_MODEL_NAME = "yolov8n-face.pt"


# ─────────────────────────────────────────────────────────────────
# 模型下载工具
# ─────────────────────────────────────────────────────────────────

def _download(url: str, dest: Path, desc: str = "") -> None:
    """下载文件到 dest，显示简单进度"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[LocalModelBackend] 下载 {desc or url} → {dest}")

    def _progress(block_num, block_size, total_size):
        if total_size > 0:
            pct = min(100, block_num * block_size * 100 // total_size)
            print(f"\r  进度: {pct}%", end="", flush=True)

    urllib.request.urlretrieve(url, str(dest), reporthook=_progress)
    print()


def _resolve_model_path(config: "LocalModelConfig", want_face: bool) -> str | None:
    """
    解析最终使用的模型路径。

    返回：
        路径字符串（ultralytics YOLO 接受 "yolov8n.pt" 或本地路径）
        None = 让 ultralytics 使用默认模型
    """
    # 用户显式指定路径
    if config.model_path:
        return config.model_path

    # 优先尝试人脸专用模型
    if want_face:
        face_cached = CACHE_DIR / FACE_MODEL_NAME
        if face_cached.exists():
            return str(face_cached)

    # 自定义下载 URL
    if config.model_url:
        model_name = os.path.basename(config.model_url)
        dest = CACHE_DIR / model_name
        if not dest.exists():
            _download(config.model_url, dest, desc=model_name)
        return str(dest)

    # 默认：让 ultralytics 自动下载
    return DEFAULT_YOLO_MODEL


# ─────────────────────────────────────────────────────────────────
# YOLO 后端（ultralytics）
# ─────────────────────────────────────────────────────────────────

class _YoloBackend:
    """ultralytics YOLOv8 推理封装"""

    def __init__(self, model_path: str, device: str, confidence: float,
                 iou: float, targets: list[str]) -> None:
        from ultralytics import YOLO  # noqa: PLC0415
        print(f"[LocalModelBackend] 加载 YOLO 模型: {model_path} (device={device})")
        self._model = YOLO(model_path)
        self._device = device
        self._conf = confidence
        self._iou = iou
        self._targets = set(targets)

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self._model.predict(
            image,
            device=self._device,
            conf=self._conf,
            iou=self._iou,
            verbose=False,
        )
        detections: list[Detection] = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                # 模型直接输出的类别名（人脸专用模型为 "face"；通用模型查 COCO_LABEL_MAP）
                raw_label = r.names.get(cls_id, "")
                label = _map_label(raw_label, cls_id, self._targets)
                if label is None:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                detections.append(Detection(
                    label=label,
                    confidence=float(box.conf[0]),
                    bbox=(x1, y1, x2, y2),
                    class_id=cls_id,
                ))
        detections.sort(key=lambda d: -d.confidence)
        return detections


# ─────────────────────────────────────────────────────────────────
# OpenCV DNN fallback（YOLOv3）
# ─────────────────────────────────────────────────────────────────

_OPENCV_LABELS = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


class _OpenCVDnnBackend:
    """OpenCV DNN YOLOv3 推理封装（ultralytics 不可用时的 fallback）"""

    def __init__(self, config: "LocalModelConfig", targets: list[str]) -> None:
        import cv2  # noqa: PLC0415
        weights_path = CACHE_DIR / "yolov3.weights"
        config_path  = CACHE_DIR / "yolov3.cfg"
        if not weights_path.exists():
            _download(config.opencv_weights_url, weights_path, "yolov3.weights")
        if not config_path.exists():
            _download(config.opencv_config_url, config_path, "yolov3.cfg")

        self._net = cv2.dnn.readNetFromDarknet(str(config_path), str(weights_path))
        self._conf = config.confidence
        self._targets = set(targets)
        layer_names = self._net.getLayerNames()
        out_idx = self._net.getUnconnectedOutLayers()
        self._output_layers = [layer_names[i - 1] for i in out_idx.flatten()]
        print("[LocalModelBackend] 使用 OpenCV DNN YOLOv3 fallback")

    def detect(self, image: np.ndarray) -> list[Detection]:
        import cv2  # noqa: PLC0415
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
        self._net.setInput(blob)
        outs = self._net.forward(self._output_layers)

        detections: list[Detection] = []
        for out in outs:
            for det in out:
                scores = det[5:]
                cls_id = int(np.argmax(scores))
                conf = float(scores[cls_id])
                if conf < self._conf:
                    continue
                raw_label = _OPENCV_LABELS[cls_id] if cls_id < len(_OPENCV_LABELS) else ""
                label = _map_label(raw_label, cls_id, self._targets)
                if label is None:
                    continue
                cx, cy, bw, bh = det[0]*w, det[1]*h, det[2]*w, det[3]*h
                x1, y1 = int(cx - bw/2), int(cy - bh/2)
                x2, y2 = int(cx + bw/2), int(cy + bh/2)
                detections.append(Detection(
                    label=label, confidence=conf,
                    bbox=(max(0,x1), max(0,y1), min(w,x2), min(h,y2)),
                    class_id=cls_id,
                ))
        detections.sort(key=lambda d: -d.confidence)
        return detections


# ─────────────────────────────────────────────────────────────────
# 标签映射工具
# ─────────────────────────────────────────────────────────────────

def _map_label(raw_label: str, cls_id: int, targets: set[str]) -> str | None:
    """
    将模型输出的原始标签映射为脱敏标签。
    不在 targets 中则返回 None（跳过）。
    """
    raw = raw_label.lower()

    # 人脸专用模型直接输出 "face"
    if raw in ("face",):
        return "face" if "face" in targets else None

    # 通用 COCO：person 类近似代替 face
    if raw in ("person",):
        if "face" in targets:
            return "face"
        if "person" in targets:
            return "person"
        return None

    # 车辆类 → license_plate（近似：车辆下部区域视为车牌位置）
    if raw in ("car", "truck", "bus", "motorbike", "bicycle"):
        return "license_plate" if "license_plate" in targets else None

    # 其他已在 targets 中的标签直接透传
    if raw in targets:
        return raw

    return None


# ─────────────────────────────────────────────────────────────────
# 公开后端类
# ─────────────────────────────────────────────────────────────────

class LocalModelBackend(DesensitizeBackend):
    """
    本地模型后端（默认）。

    优先级：
        1. ultralytics YOLOv8（自动下载权重）
        2. OpenCV DNN YOLOv3（fallback，无需 ultralytics）

    示例：
        from preprocess.config import LocalModelConfig
        from preprocess.desensitize.backends.local_model import LocalModelBackend

        cfg = LocalModelConfig(device="cpu", confidence=0.5)
        backend = LocalModelBackend(targets=["face", "license_plate"], config=cfg)

        import cv2
        img = cv2.imread("frame.jpg")
        dets = backend.detect_image(img)
        print(f"检测到 {len(dets)} 个目标")
    """

    BACKEND_NAME = "local_model"

    def __init__(self, targets: list[str], config: "LocalModelConfig") -> None:
        super().__init__(targets)
        self._config = config
        self._impl: _YoloBackend | _OpenCVDnnBackend | None = None

    def _load(self) -> None:
        """懒加载模型（首次 detect 时触发）"""
        if self._impl is not None:
            return

        want_face = "face" in self.targets
        model_path = _resolve_model_path(self._config, want_face)

        try:
            self._impl = _YoloBackend(
                model_path=model_path,
                device=self._config.device,
                confidence=self._config.confidence,
                iou=self._config.iou_threshold,
                targets=self.targets,
            )
        except ImportError:
            print("[LocalModelBackend] ultralytics 未安装，使用 OpenCV DNN fallback")
            self._impl = _OpenCVDnnBackend(self._config, self.targets)

    def warmup(self) -> None:
        """主动触发模型加载（可在 pipeline 启动时调用以减少首帧延迟）"""
        self._load()

    def detect_image(self, image: np.ndarray) -> list[Detection]:
        """
        对图片进行检测，返回命中 targets 的所有目标。

        参数：
            image: BGR 图片（OpenCV 格式）

        返回：
            list[Detection]，按置信度降序

        示例：
            dets = backend.detect_image(cv2.imread("photo.jpg"))
        """
        self._load()
        return self._impl.detect(image)
