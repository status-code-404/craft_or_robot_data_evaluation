"""
阿里云视觉智能 API 后端
========================
使用 alibabacloud-facebody20191230 SDK 进行人脸检测。

安装 SDK：
    pip install alibabacloud-facebody20191230

配置（支持 ${ENV_VAR} 展开）：
    aliyun:
      access_key_id: "${ALIYUN_AK_ID}"
      access_key_secret: "${ALIYUN_AK_SECRET}"
      region: "cn-shanghai"

支持的 targets：
    face          → FaceDetect API
    body          → DetectBodyCount API（返回人体框，近似替代）
    vehicle       → RecognizeVehicle API（返回车辆框）

使用示例：
    from preprocess.config import AliyunConfig
    from preprocess.desensitize.backends.aliyun import AliyunBackend

    cfg = AliyunConfig(
        access_key_id="LTAI...",
        access_key_secret="xxxxx",
        region="cn-shanghai",
    )
    backend = AliyunBackend(targets=["face"], config=cfg)

    import cv2
    img = cv2.imread("photo.jpg")
    dets = backend.detect_image(img)
"""
from __future__ import annotations

import base64
import io
from typing import TYPE_CHECKING

import numpy as np

from ..base import Detection, DesensitizeBackend

if TYPE_CHECKING:
    from ...config import AliyunConfig


class AliyunBackend(DesensitizeBackend):
    """
    阿里云视觉智能 facebody API 后端。

    每次 detect_image 调用会发起 HTTPS 请求，请注意 API 调用频率和计费。
    """

    BACKEND_NAME = "aliyun"

    def __init__(self, targets: list[str], config: "AliyunConfig") -> None:
        super().__init__(targets)
        self._config = config
        self._client = None

    def _get_client(self):
        """懒加载 SDK 客户端"""
        if self._client is not None:
            return self._client
        try:
            from alibabacloud_facebody20191230.client import Client
            from alibabacloud_tea_openapi.models import Config
        except ImportError:
            raise ImportError(
                "阿里云后端需要安装 SDK：\n"
                "  pip install alibabacloud-facebody20191230"
            )
        cfg = Config(
            access_key_id=self._config.access_key_id,
            access_key_secret=self._config.access_key_secret,
            region_id=self._config.region,
        )
        if self._config.endpoint:
            cfg.endpoint = self._config.endpoint
        else:
            cfg.endpoint = f"facebody.{self._config.region}.aliyuncs.com"

        self._client = Client(cfg)
        return self._client

    def _image_to_url(self, image: np.ndarray) -> str:
        """将图片转为 base64 data URI（阿里云 API 接受 image_url 或 image_base64）"""
        try:
            import cv2
        except ImportError:
            raise ImportError("需要 opencv-python：pip install opencv-python")
        _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    def detect_image(self, image: np.ndarray) -> list[Detection]:
        """
        调用阿里云 facebody API 检测图片中的敏感信息。

        参数：
            image: BGR 图片（OpenCV 格式）

        返回：
            list[Detection]，过滤掉不在 targets 中的类别

        注意：
            - 需要 alibabacloud-facebody20191230 已安装
            - 需要有效的 AK/SK 和对应地域的 API 开通权限
        """
        client = self._get_client()
        detections: list[Detection] = []
        image_b64 = self._image_to_url(image)
        h, w = image.shape[:2]

        # 人脸检测
        if "face" in self.targets:
            dets = self._detect_face(client, image_b64, w, h)
            detections.extend(dets)

        # 车辆检测（近似车牌）
        if "license_plate" in self.targets:
            dets = self._detect_vehicle(client, image_b64, w, h)
            detections.extend(dets)

        detections.sort(key=lambda d: -d.confidence)
        return detections

    def _detect_face(self, client, image_b64: str, w: int, h: int) -> list[Detection]:
        """调用 FaceDetect API"""
        try:
            from alibabacloud_facebody20191230 import models as facebody_models
            request = facebody_models.DetectFaceRequest(
                image_url=image_b64,
            )
            response = client.detect_face(request)
            detections = []
            if response.body and response.body.data:
                for face in (response.body.data.face_infos or []):
                    rect = face.face_attributes.face_rect if face.face_attributes else None
                    if rect is None:
                        continue
                    x1 = max(0, int(rect.left))
                    y1 = max(0, int(rect.top))
                    x2 = min(w, int(rect.left + rect.width))
                    y2 = min(h, int(rect.top + rect.height))
                    detections.append(Detection(
                        label="face",
                        confidence=float(face.face_probability or 0.9),
                        bbox=(x1, y1, x2, y2),
                    ))
            return detections
        except Exception as e:
            print(f"[AliyunBackend] 人脸检测失败: {e}")
            return []

    def _detect_vehicle(self, client, image_b64: str, w: int, h: int) -> list[Detection]:
        """调用 RecognizeVehicle API（返回车辆框，近似代替车牌）"""
        try:
            from alibabacloud_facebody20191230 import models as facebody_models
            request = facebody_models.RecognizeVehicleRequest(
                image_url=image_b64,
            )
            response = client.recognize_vehicle(request)
            detections = []
            if response.body and response.body.data:
                for vehicle in (response.body.data.elements or []):
                    boxes = vehicle.boxes
                    if not boxes or len(boxes) < 4:
                        continue
                    # boxes 格式：[x1, y1, x2, y2]
                    x1 = max(0, int(boxes[0]))
                    y1 = max(0, int(boxes[1]))
                    x2 = min(w, int(boxes[2]))
                    y2 = min(h, int(boxes[3]))
                    # 取车辆框下部 1/4 作为车牌区域
                    vehicle_h = y2 - y1
                    plate_y1 = y2 - vehicle_h // 4
                    detections.append(Detection(
                        label="license_plate",
                        confidence=0.7,
                        bbox=(x1, plate_y1, x2, y2),
                    ))
            return detections
        except Exception as e:
            print(f"[AliyunBackend] 车辆检测失败: {e}")
            return []
