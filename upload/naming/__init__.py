"""
upload.naming — 文件命名规范 + 时间戳对齐子包
==============================================

核心命名规范（继承自 upload.standards）：
    {robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}.{ext}

    示例：bot01_20260327T103000_lidar_000001_1711533000123.pcd

公开 API：
    validator          — 单文件 / 目录合规校验
    renamer            — 批量重命名（非合规 → 合规）
    timestamp_aligner  — 多模态帧对齐
"""

from .validator import validate_file, validate_session_dir, FileValidationResult, SessionValidationReport
from .renamer import batch_rename, RenameCandidate, RenameStrategy
from .timestamp_aligner import TimestampAligner, AlignedGroup, FrameEntry

__all__ = [
    # validator
    "validate_file",
    "validate_session_dir",
    "FileValidationResult",
    "SessionValidationReport",
    # renamer
    "batch_rename",
    "RenameCandidate",
    "RenameStrategy",
    # aligner
    "TimestampAligner",
    "AlignedGroup",
    "FrameEntry",
]
