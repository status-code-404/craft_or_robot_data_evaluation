"""
场景语义分析
============
双模式场景理解：
  1. Claude Vision API（推荐）：有 ANTHROPIC_API_KEY 时自动启用，
     抽取关键帧发给 Claude，返回结构化中文场景描述。
  2. YOLO 本地推理（降级）：无 API Key 时自动启用，
     用 YOLOv8/YOLOv3 检测主要目标，配合亮度/光流启发式估计场景类型。

安装：
    pip install anthropic          # （可选）Claude Vision 模式
    pip install ultralytics        # （可选）YOLO 精度更高；未安装则用 OpenCV DNN
    pip install opencv-python      # 两种模式均需要

配置 API Key（任选其一）：
    export ANTHROPIC_API_KEY="sk-ant-..."
    # 或在 ScoringConfig 中配置 scene_api_key
"""
from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import ScoringConfig

_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}

_CLAUDE_MODEL = "claude-sonnet-4-6"

_CLAUDE_PROMPT = """你是机器人数据质量评估专家。我将提供来自同一录制 Session 的若干关键帧图片。

请分析这些帧，输出一个 JSON 对象，字段如下（所有字段均用中文）：

{
  "scene_type": "场景类型（如：室内工厂/室外园区/实验室/仓储/办公/家庭/未知）",
  "activity_type": "主要活动（如：双足步行/机械臂操作/轮式导航/静止拍摄/人员行走/未检测到活动）",
  "camera_view": "摄像头视角（如：正前方/侧面/俯视/斜上方/车载/手持/固定机位）",
  "lighting": "光照条件（如：明亮均匀/自然光/昏暗/强烈背光/混合光/闪烁）",
  "key_objects": ["场景中的关键物体列表，最多5个"],
  "quality_observations": "与数据质量相关的观察（运动模糊、遮挡、光照变化、稳定性等，2-3句话）",
  "description": "综合场景描述，3-5句话，包含场景背景、拍摄目的推断、采集环境特征"
}

只输出 JSON，不要任何额外说明。"""

# YOLO COCO 类别 → 场景推断映射
_YOLO_SCENE_CLUES: dict[str, list[str]] = {
    "工厂/仓储":    ["forklift", "suitcase", "umbrella", "scissors", "bottle"],
    "室内办公":     ["laptop", "keyboard", "mouse", "monitor", "chair", "desk"],
    "户外":         ["car", "truck", "bicycle", "motorcycle", "traffic light", "stop sign"],
    "实验室/研究":  ["book", "clock", "cell phone", "remote"],
    "家庭/生活":    ["couch", "bed", "dining table", "refrigerator", "microwave", "tv"],
}
_PERSON_LABELS = {"person"}
_ROBOT_LABELS  = {"robot"}  # YOLO 默认不含 robot 类，仅占位


@dataclass
class SceneContext:
    """场景分析结果（Claude Vision 或 YOLO 本地推理）"""
    scene_type: str = "未分析"
    activity_type: str = "未知"
    camera_view: str = "未知"
    lighting: str = "未知"
    key_objects: list[str] = field(default_factory=list)
    quality_observations: str = ""
    description: str = ""
    # 元信息
    mode: str = ""            # "claude" | "yolo" | "skip"
    frames_analyzed: int = 0
    model_used: str = ""
    error: str = ""           # 非空表示分析失败或降级


class SceneAnalyzer:
    """
    场景语义分析器（双模式自动切换）。

    示例：
        analyzer = SceneAnalyzer()
        ctx = analyzer.analyze(session_dir, config)
        print(ctx.scene_type, ctx.description)
    """

    def __init__(
        self,
        api_key: str | None = None,
        claude_model: str = _CLAUDE_MODEL,
        max_frames: int = 4,
    ) -> None:
        self._api_key   = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._claude_model = claude_model
        self._max_frames   = max_frames

    def analyze(self, session_dir: str, config: "ScoringConfig | None" = None) -> SceneContext:
        """
        对 Session 目录执行场景分析。
        优先使用 Claude Vision，无 API Key 时自动降级到 YOLO。
        """
        # 提取关键帧（两种模式均需要 OpenCV）
        frames = self._extract_frames(session_dir, config)
        if not frames:
            return SceneContext(
                mode="skip",
                error="未找到可分析的视频/图片文件（需要 opencv-python）",
            )

        if self._api_key:
            return self._analyze_claude(frames)
        else:
            return self._analyze_yolo(session_dir, frames, config)

    # ─────────────────────────────────────────────────────────────
    # 关键帧提取（共用）
    # ─────────────────────────────────────────────────────────────

    def _extract_frames(
        self,
        session_dir: str,
        config: "ScoringConfig | None",
    ) -> list[tuple[bytes, "np.ndarray"]]:
        """
        返回 [(jpeg_bytes, bgr_array), ...]；
        优先取第一个视频文件的均匀采样帧，没有视频则取前 N 张图片。
        """
        try:
            import cv2
        except ImportError:
            return []

        w = min(getattr(config, "report_thumbnail_width",  160) * 4, 1280)
        h = min(getattr(config, "report_thumbnail_height", 90)  * 4, 720)

        video_files: list[str] = []
        image_files: list[str] = []
        for entry in sorted(Path(session_dir).iterdir()):
            if not entry.is_file():
                continue
            ext = entry.suffix.lower()
            if ext in _VIDEO_EXTS:
                video_files.append(str(entry))
            elif ext in _IMAGE_EXTS:
                image_files.append(str(entry))

        frames: list[tuple[bytes, np.ndarray]] = []

        if video_files:
            cap = cv2.VideoCapture(video_files[0])
            if cap.isOpened():
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                n = min(self._max_frames, total)
                indices = [int(total * i / max(n - 1, 1)) for i in range(n)]
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if ret:
                        thumb = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                        _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        frames.append((buf.tobytes(), thumb))
                cap.release()

        if not frames and image_files:
            for fpath in image_files[: self._max_frames]:
                img = cv2.imread(fpath)
                if img is None:
                    continue
                thumb = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
                frames.append((buf.tobytes(), thumb))

        return frames

    # ─────────────────────────────────────────────────────────────
    # 模式 1：Claude Vision API
    # ─────────────────────────────────────────────────────────────

    def _analyze_claude(self, frames: list[tuple[bytes, "np.ndarray"]]) -> SceneContext:
        try:
            import anthropic  # type: ignore
        except ImportError:
            return self._analyze_yolo_from_frames(frames, error="anthropic 未安装，已降级 YOLO")

        client = anthropic.Anthropic(api_key=self._api_key)
        content: list[dict] = []
        for i, (jpeg_bytes, _) in enumerate(frames):
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.b64encode(jpeg_bytes).decode("ascii"),
                },
            })
            content.append({"type": "text", "text": f"（第 {i+1}/{len(frames)} 帧）"})
        content.append({"type": "text", "text": _CLAUDE_PROMPT})

        try:
            resp = client.messages.create(
                model=self._claude_model,
                max_tokens=1024,
                messages=[{"role": "user", "content": content}],
            )
            raw = resp.content[0].text.strip()
        except Exception as e:
            return self._analyze_yolo_from_frames(
                frames, error=f"Claude API 调用失败（{e}），已降级 YOLO"
            )

        return self._parse_claude_json(raw, len(frames))

    def _parse_claude_json(self, raw: str, frames_analyzed: int) -> SceneContext:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return SceneContext(
                description=raw[:500],
                frames_analyzed=frames_analyzed,
                mode="claude",
                model_used=self._claude_model,
                error="响应非标准 JSON，已保存原始文本",
            )
        return SceneContext(
            scene_type          = data.get("scene_type",          "未知"),
            activity_type       = data.get("activity_type",       "未知"),
            camera_view         = data.get("camera_view",         "未知"),
            lighting            = data.get("lighting",            "未知"),
            key_objects         = data.get("key_objects",         []),
            quality_observations= data.get("quality_observations",""),
            description         = data.get("description",        ""),
            frames_analyzed     = frames_analyzed,
            mode                = "claude",
            model_used          = self._claude_model,
        )

    # ─────────────────────────────────────────────────────────────
    # 模式 2：YOLO 本地推理（降级）
    # ─────────────────────────────────────────────────────────────

    def _analyze_yolo(
        self,
        session_dir: str,
        frames: list[tuple[bytes, "np.ndarray"]],
        config: "ScoringConfig | None",
    ) -> SceneContext:
        return self._analyze_yolo_from_frames(frames)

    def _analyze_yolo_from_frames(
        self,
        frames: list[tuple[bytes, "np.ndarray"]],
        error: str = "",
    ) -> SceneContext:
        """用 YOLO 或 OpenCV DNN 检测目标，启发式推断场景信息"""
        import cv2

        all_labels: list[str] = []
        brightnesses: list[float] = []
        flow_mags: list[float] = []

        bgr_frames = [arr for _, arr in frames]

        # 亮度分析
        for bgr in bgr_frames:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            brightnesses.append(float(gray.mean()))

        # 光流（动感程度）
        if len(bgr_frames) >= 2:
            for i in range(len(bgr_frames) - 1):
                g1 = cv2.cvtColor(bgr_frames[i],   cv2.COLOR_BGR2GRAY)
                g2 = cv2.cvtColor(bgr_frames[i+1], cv2.COLOR_BGR2GRAY)
                flow = cv2.calcOpticalFlowFarneback(
                    g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                flow_mags.append(float(mag.mean()))

        # YOLO 目标检测
        yolo_ok = False
        try:
            from ultralytics import YOLO  # type: ignore
            model = YOLO("yolov8n.pt")
            for _, arr in frames:
                results = model(arr, verbose=False)
                for r in results:
                    for cls_id in r.boxes.cls.tolist():
                        all_labels.append(model.names[int(cls_id)])
            yolo_ok = True
        except Exception:
            pass

        if not yolo_ok:
            # OpenCV DNN YOLOv3 fallback（若权重文件存在）
            cache = Path.home() / ".cache" / "preprocess" / "models"
            cfg_path  = str(cache / "yolov3.cfg")
            weights_path = str(cache / "yolov3.weights")
            names_path   = str(cache / "coco.names")
            if Path(cfg_path).exists() and Path(weights_path).exists():
                try:
                    net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
                    coco_names = Path(names_path).read_text().strip().split("\n") if Path(names_path).exists() else []
                    out_layers = [net.getLayerNames()[i - 1] for i in net.getUnconnectedOutLayers()]
                    for _, arr in frames:
                        blob = cv2.dnn.blobFromImage(arr, 1/255.0, (416, 416), swapRB=True, crop=False)
                        net.setInput(blob)
                        outs = net.forward(out_layers)
                        for out in outs:
                            for det in out:
                                scores = det[5:]
                                cls_id = int(np.argmax(scores))
                                if scores[cls_id] > 0.4 and cls_id < len(coco_names):
                                    all_labels.append(coco_names[cls_id])
                except Exception:
                    pass

        # ── 启发式推断 ─────────────────────────────────────────────
        # 场景类型
        from collections import Counter
        label_counts = Counter(all_labels)
        scene_type = _infer_scene_type(label_counts)

        # 人员 / 机器人
        has_person = any(lb in _PERSON_LABELS for lb in all_labels)
        activity = _infer_activity(has_person, flow_mags)

        # 光照
        avg_brightness = float(np.mean(brightnesses)) if brightnesses else 128.0
        lighting = (
            "明亮均匀"  if avg_brightness > 160 else
            "正常光照"  if avg_brightness > 80  else
            "昏暗"      if avg_brightness > 40  else
            "极暗"
        )

        # 主要目标列表
        key_objects = [lb for lb, _ in label_counts.most_common(5)]

        # 运动描述
        avg_flow = float(np.mean(flow_mags)) if flow_mags else 0.0
        motion_desc = (
            "画面基本静止" if avg_flow < 1.0 else
            "存在中等幅度运动" if avg_flow < 5.0 else
            "画面运动明显，注意运动模糊"
        )

        description = (
            f"场景类型：{scene_type}。"
            f"主要检测到：{'、'.join(key_objects) if key_objects else '无明显目标'}。"
            f"光照条件：{lighting}（平均亮度 {avg_brightness:.0f}）。"
            f"{motion_desc}。"
            f"（由 YOLO 本地推理生成，精度有限）"
        )

        return SceneContext(
            scene_type          = scene_type,
            activity_type       = activity,
            camera_view         = "未知（需人工标注）",
            lighting            = lighting,
            key_objects         = key_objects,
            quality_observations= motion_desc,
            description         = description,
            frames_analyzed     = len(frames),
            mode                = "yolo",
            model_used          = "yolov8n / yolov3 / heuristic",
            error               = error,
        )


# ─────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────

def _infer_scene_type(label_counts: "Counter") -> str:
    scores: dict[str, int] = {k: 0 for k in _YOLO_SCENE_CLUES}
    for label in label_counts:
        for scene, clues in _YOLO_SCENE_CLUES.items():
            if label in clues:
                scores[scene] += label_counts[label]
    if any(v > 0 for v in scores.values()):
        return max(scores, key=lambda k: scores[k])
    return "未知"


def _infer_activity(has_person: bool, flow_mags: list[float]) -> str:
    avg_flow = float(np.mean(flow_mags)) if flow_mags else 0.0
    if has_person and avg_flow > 3.0:
        return "人员行走或活动"
    if has_person:
        return "人员静止或缓慢移动"
    if avg_flow > 5.0:
        return "快速运动（机器/载体）"
    if avg_flow > 1.0:
        return "缓慢运动（导航/操作）"
    return "静止拍摄"
