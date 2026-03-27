"""
清晰度评分
==========
对视频/深度图/RGB图进行帧级清晰度评分（Laplacian 方差法）。

复用：data_quality_agent/tools/video_clarity.py 的 _laplacian_variance()

评分公式：
    frame_score = clamp(lap_variance / blur_threshold * 100, 0, 100)
    overall_score = mean(frame_scores)，额外惩罚高模糊帧比例

帧级输出：
    每个采样帧的 (timestamp_ms, score, thumbnail_b64)
    best_frames / worst_frames 供报告展示
"""
from __future__ import annotations

import base64
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .base import BaseMetric, MetricResult, FrameScore, make_status

if TYPE_CHECKING:
    from ..config import ScoringConfig

_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".tif"}


class ClarityMetric(BaseMetric):
    """
    清晰度评分。

    对 session 目录中 video/depth/rgb 模态的文件逐帧（采样）计算清晰度：
      - 视频：按 clarity_sample_fps 降采样，每帧算 Laplacian 方差
      - 单帧图片：直接计算
    """

    NAME = "clarity"
    DISPLAY_NAME = "清晰度"
    DEFAULT_WEIGHT = 0.20

    def score(self, session_dir: str, config: "ScoringConfig") -> MetricResult:
        weight = self.get_weight(config)
        try:
            import cv2
        except ImportError:
            return self._skip_result("需要 opencv-python")

        # 扫描 video/depth/rgb 模态文件
        files = _find_visual_files(session_dir)
        if not files:
            return self._skip_result("未找到视频或图片文件（video/depth/rgb 模态）")

        all_frame_scores: list[FrameScore] = []
        file_details: list[dict] = []

        for fpath, modality in files:
            ext = Path(fpath).suffix.lower()
            if ext in _VIDEO_EXTS:
                fscores, fdet = _score_video(fpath, modality, config, cv2)
            else:
                fscores, fdet = _score_image(fpath, modality, config, cv2)
            all_frame_scores.extend(fscores)
            file_details.append(fdet)

        if not all_frame_scores:
            return self._skip_result("所有文件均无法读取")

        valid_scores = [f.score for f in all_frame_scores if f.score >= 0]
        if not valid_scores:
            return self._skip_result("无法计算清晰度分数")

        mean_score = float(np.mean(valid_scores))
        blurry_count = sum(1 for s in valid_scores if s < 40)
        blurry_ratio = blurry_count / len(valid_scores)

        # 模糊帧过多时额外惩罚
        penalty = max(0.0, (blurry_ratio - 0.2) * 50)
        final_score = round(max(0.0, mean_score - penalty), 1)

        issues = []
        recommendations = []
        if blurry_ratio > 0.3:
            issues.append(f"{blurry_count} 帧（{blurry_ratio*100:.0f}%）清晰度低于阈值")
            recommendations.append("检查相机镜头是否污染，或降低机器人运动速度")
        elif blurry_ratio > 0.1:
            issues.append(f"{blurry_count} 帧存在模糊（{blurry_ratio*100:.0f}%）")

        summary = (
            f"平均清晰度 {mean_score:.1f} 分，"
            f"共分析 {len(valid_scores)} 帧，"
            f"模糊帧 {blurry_count} 帧（{blurry_ratio*100:.0f}%）"
        )

        return MetricResult(
            name=self.NAME,
            display_name=self.DISPLAY_NAME,
            score=final_score,
            weight=weight,
            status=make_status(final_score),
            summary=summary,
            frame_scores=all_frame_scores,
            issues=issues,
            recommendations=recommendations,
            details={
                "mean_score":      round(mean_score, 2),
                "blurry_frames":   blurry_count,
                "blurry_ratio":    round(blurry_ratio, 3),
                "total_frames":    len(valid_scores),
                "blur_threshold":  config.clarity_blur_threshold,
                "files_analyzed":  file_details,
            },
        )


# ─────────────────────────────────────────────────────────────────
# 内部工具
# ─────────────────────────────────────────────────────────────────

def _find_visual_files(session_dir: str) -> list[tuple[str, str]]:
    """返回 [(file_path, modality), ...]，仅 video/depth/rgb 模态"""
    result = []
    for entry in sorted(Path(session_dir).iterdir()):
        if not entry.is_file():
            continue
        name = entry.name
        # 从文件名中解析模态（标准命名格式）
        from upload.standards import parse_filename  # 已在 completeness 中加载
        parsed = parse_filename(name)
        if parsed is None:
            # 非标准命名，按扩展名猜测
            ext = entry.suffix.lower()
            if ext in _VIDEO_EXTS:
                result.append((str(entry), "video"))
            elif ext in _IMAGE_EXTS:
                result.append((str(entry), "rgb"))
        else:
            mod = parsed["modality"]
            if mod in ("video", "depth", "rgb", "rgbd"):
                result.append((str(entry), mod))
    return result


def _laplacian_variance(frame) -> float:
    """计算灰度图的 Laplacian 方差（越大越清晰）"""
    import cv2
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _frame_to_thumbnail_b64(frame, width: int, height: int) -> str:
    """将 BGR 帧压缩为 base64 JPEG 缩略图"""
    import cv2
    thumb = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _variance_to_score(variance: float, threshold: float) -> float:
    """Laplacian 方差 → 清晰度分（0-100）"""
    return float(min(100.0, variance / max(threshold, 1.0) * 100.0))


def _score_video(
    fpath: str, modality: str, config: "ScoringConfig", cv2
) -> tuple[list[FrameScore], dict]:
    """对单个视频文件评分，返回 (frame_scores, file_detail)"""
    cap = cv2.VideoCapture(fpath)
    if not cap.isOpened():
        return [], {"file": os.path.basename(fpath), "error": "无法打开"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_interval = max(1, int(fps / max(0.1, config.clarity_sample_fps)))

    frame_scores: list[FrameScore] = []
    frame_idx = 0
    sampled = 0
    thumb_w, thumb_h = config.report_thumbnail_width, config.report_thumbnail_height

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_interval == 0 and sampled < config.clarity_max_frames:
            var = _laplacian_variance(frame)
            sc = _variance_to_score(var, config.clarity_blur_threshold)
            # 只为最高/最低分帧保存缩略图（后续在 scorer 中筛选）
            thumb = _frame_to_thumbnail_b64(frame, thumb_w, thumb_h)
            ts_ms = int(frame_idx / fps * 1000)
            frame_scores.append(FrameScore(
                frame_index=frame_idx,
                timestamp_ms=ts_ms,
                score=round(sc, 1),
                issues=["模糊帧"] if sc < 40 else [],
                thumbnail_b64=thumb,
            ))
            sampled += 1
        frame_idx += 1

    cap.release()
    return frame_scores, {
        "file": os.path.basename(fpath),
        "total_frames": total_frames,
        "sampled_frames": sampled,
        "fps": round(fps, 1),
    }


def _score_image(
    fpath: str, modality: str, config: "ScoringConfig", cv2
) -> tuple[list[FrameScore], dict]:
    """对单张图片评分"""
    img = cv2.imread(fpath)
    if img is None:
        return [], {"file": os.path.basename(fpath), "error": "无法读取"}
    var = _laplacian_variance(img)
    sc = _variance_to_score(var, config.clarity_blur_threshold)
    thumb_w, thumb_h = config.report_thumbnail_width, config.report_thumbnail_height
    thumb = _frame_to_thumbnail_b64(img, thumb_w, thumb_h)
    return [FrameScore(
        frame_index=0, timestamp_ms=0, score=round(sc, 1),
        issues=["模糊"] if sc < 40 else [], thumbnail_b64=thumb,
    )], {"file": os.path.basename(fpath), "variance": round(var, 2)}
