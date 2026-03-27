"""
通用 REST API 后端
==================
将图片 base64 编码后 POST 到任意检测 API。

接口约定（默认格式）：

  请求（POST JSON）：
      {
        "image": "<base64_encoded_image>",
        "targets": ["face", "license_plate"]
      }

  响应（JSON）：
      {
        "detections": [
          {"label": "face", "confidence": 0.93, "bbox": [x1, y1, x2, y2]},
          ...
        ]
      }

支持 xyxy（左上-右下）和 COCO（xywh，左上-宽高）两种 bbox 格式，
通过 config.bbox_format 配置。

使用示例：
    from preprocess.config import UrlApiConfig
    from preprocess.desensitize.backends.url_api import UrlApiBackend

    cfg = UrlApiConfig(url="http://my-server:8080/detect", timeout_sec=15)
    backend = UrlApiBackend(targets=["face"], config=cfg)

    import cv2
    img = cv2.imread("photo.jpg")
    dets = backend.detect_image(img)
"""
from __future__ import annotations

import base64
import time
from typing import TYPE_CHECKING

import numpy as np

from ..base import Detection, DesensitizeBackend

if TYPE_CHECKING:
    from ...config import UrlApiConfig


class UrlApiBackend(DesensitizeBackend):
    """
    通用 REST API 检测后端。

    任何符合接口约定的服务（本地 FastAPI / 云端微服务）均可接入。
    """

    BACKEND_NAME = "url_api"

    def __init__(self, targets: list[str], config: "UrlApiConfig") -> None:
        super().__init__(targets)
        self._config = config

    def detect_image(self, image: np.ndarray) -> list[Detection]:
        """
        将图片编码为 base64 后 POST 到 API，解析返回的检测结果。

        参数：
            image: BGR 图片（OpenCV 格式）

        返回：
            list[Detection]，过滤掉不在 targets 中的类别

        异常：
            ConnectionError: 请求失败且超过重试次数
        """
        try:
            import cv2
            import requests
        except ImportError as e:
            raise ImportError(f"URL API 后端需要 opencv-python 和 requests：{e}")

        # 编码图片
        _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

        payload = {"image": b64, "targets": self.targets}
        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"

        # 带重试的请求
        last_exc: Exception | None = None
        for attempt in range(self._config.max_retries + 1):
            try:
                resp = requests.post(
                    self._config.url,
                    json=payload,
                    headers=headers,
                    timeout=self._config.timeout_sec,
                )
                resp.raise_for_status()
                return self._parse_response(resp.json(), image.shape)
            except Exception as exc:
                last_exc = exc
                if attempt < self._config.max_retries:
                    time.sleep(1.0 * (attempt + 1))  # 指数退避

        raise ConnectionError(
            f"URL API 请求失败（重试 {self._config.max_retries} 次）: {last_exc}"
        )

    def _parse_response(self, data: dict, image_shape: tuple) -> list[Detection]:
        """解析 API 响应，支持 xyxy 和 coco（xywh）格式"""
        h, w = image_shape[:2]
        raw_dets = data.get("detections", [])
        detections: list[Detection] = []

        for item in raw_dets:
            label = str(item.get("label", "")).lower()
            if label not in self.targets:
                continue
            confidence = float(item.get("confidence", 0.0))
            bbox_raw = item.get("bbox", [])
            if len(bbox_raw) < 4:
                continue

            if self._config.bbox_format == "coco":
                # COCO 格式：[x_min, y_min, width, height]
                x1, y1, bw, bh = [float(v) for v in bbox_raw[:4]]
                x2, y2 = x1 + bw, y1 + bh
            else:
                # xyxy 格式：[x1, y1, x2, y2]
                x1, y1, x2, y2 = [float(v) for v in bbox_raw[:4]]

            detections.append(Detection(
                label=label,
                confidence=confidence,
                bbox=(
                    max(0, int(x1)), max(0, int(y1)),
                    min(w, int(x2)), min(h, int(y2)),
                ),
            ))

        detections.sort(key=lambda d: -d.confidence)
        return detections
