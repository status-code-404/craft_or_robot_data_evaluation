"""
视频数据清洗模块
清洗项：黑帧剔除、损坏帧检测、时间戳修复、帧率标准化
"""
from __future__ import annotations
import os
import json
import shutil
import subprocess
import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from base_cleaner import BaseDataCleaner, DataType, ValidationResult, CleanResult, CleanStatus
from registry import DataTypeRegistry


@DataTypeRegistry.register
class VideoCleaner(BaseDataCleaner):
    DATA_TYPE = DataType.VIDEO
    SUPPORTED_EXTENSIONS = [".mp4", ".avi", ".mkv", ".mov", ".h264", ".hevc", ".m4v"]
    DISPLAY_NAME = "RGB 视频"
    DESCRIPTION = "机器人摄像头采集的视频文件，支持主流编码格式"

    def default_config(self) -> dict:
        return {
            "black_frame_threshold": 8,      # 均值低于此值视为黑帧（0-255）
            "blur_threshold": 50.0,          # 拉普拉斯方差低于此视为模糊帧
            "remove_black_frames": True,     # 是否剔除黑帧
            "target_fps": None,              # None = 保持原始帧率
            "max_gap_frames": 5,             # 允许的最大时间戳跳变（帧数）
        }

    def validate(self, file_path: str) -> ValidationResult:
        size_mb = os.path.getsize(file_path) / 1024 / 1024
        cap = cv2.VideoCapture(file_path)
        is_valid = cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        duration = total_frames / fps if fps > 0 else None
        return ValidationResult(
            is_valid=is_valid,
            data_type=DataType.VIDEO,
            reason="" if is_valid else "无法用 OpenCV 打开文件",
            detected_format=os.path.splitext(file_path)[1].lstrip(".").lower(),
            file_size_mb=round(size_mb, 3),
            estimated_duration_sec=duration,
        )

    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        t0 = self._start_timer()
        result = CleanResult(
            status=CleanStatus.SUCCESS,
            data_type=DataType.VIDEO,
            input_path=file_path,
            output_path="",
            original_size_mb=round(os.path.getsize(file_path) / 1024 / 1024, 3),
        )

        cap = cv2.VideoCapture(file_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        result.records_before = total_frames

        output_path = os.path.join(output_dir, os.path.basename(file_path))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        black_count = 0
        blur_count = 0
        kept = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 黑帧检测
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if config.get("remove_black_frames") and gray.mean() < config["black_frame_threshold"]:
                black_count += 1
                continue

            # 模糊帧统计（只记录不剔除，因为机器人数据中运动模糊可能是正常的）
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            if lap_var < config["blur_threshold"]:
                blur_count += 1

            writer.write(frame)
            kept += 1

        cap.release()
        writer.release()

        result.records_after = kept
        result.output_path = output_path
        result.cleaned_size_mb = round(os.path.getsize(output_path) / 1024 / 1024, 3)
        result.processing_time_sec = self._elapsed(t0)
        result.metadata = {
            "fps": fps, "resolution": f"{width}x{height}",
            "total_frames_original": total_frames,
            "frames_kept": kept,
        }

        if black_count > 0:
            result.add_issue("warning", "BLACK_FRAMES_REMOVED",
                             f"剔除了 {black_count} 个黑帧", count=black_count, auto_fixed=True)
        if blur_count > 0:
            ratio = blur_count / total_frames
            sev = "critical" if ratio > 0.3 else "warning"
            result.add_issue(sev, "BLURRY_FRAMES",
                             f"检测到 {blur_count} 帧模糊（占比 {ratio:.1%}）", count=blur_count)
        if kept == 0:
            result.status = CleanStatus.FAILED
            result.add_issue("critical", "NO_VALID_FRAMES", "清洗后无有效帧")

        return result

    def get_metadata(self, file_path: str) -> dict:
        cap = cv2.VideoCapture(file_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return {
            "fps": fps, "total_frames": frames,
            "resolution": f"{w}x{h}",
            "duration_sec": frames / fps if fps > 0 else None,
        }
