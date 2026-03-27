"""
upload 包初始化
自动加载所有内置 Cleaner，方便从外部直接 import
"""
from .registry import registry, DataTypeRegistry
from .upload_manager import UploadManager
from .base_cleaner import (
    BaseDataCleaner, DataType, CleanStatus,
    ValidationResult, CleanResult, CleanIssue,
)
from .standards import (
    TIMESTAMP_COLUMN, MODALITY_NAMES,
    make_filename, parse_filename, make_session_dir,
    validate_robot_id, validate_timestamp_ms,
    ms_to_iso, ms_to_session_id, now_ms,
)
from .normalizer import (
    TimestampNormalizer, TsFormat, DetectResult,
    detect_format, detect_column_format,
    normalize_dataframe_timestamps,
    find_common_time_range, clip_to_common_range,
)
from .session import SessionPackage, SessionMeta, ModalityMeta

# 加载所有内置 cleaners（触发 @DataTypeRegistry.register 装饰器）
registry.load_builtin_cleaners()

__all__ = [
    # 核心
    "registry", "DataTypeRegistry",
    "UploadManager",
    "BaseDataCleaner", "DataType", "CleanStatus",
    "ValidationResult", "CleanResult", "CleanIssue",
    # 时间戳规范
    "TIMESTAMP_COLUMN", "MODALITY_NAMES",
    "make_filename", "parse_filename", "make_session_dir",
    "validate_robot_id", "validate_timestamp_ms",
    "ms_to_iso", "ms_to_session_id", "now_ms",
    # 时间戳归一化
    "TimestampNormalizer", "TsFormat", "DetectResult",
    "detect_format", "detect_column_format",
    "normalize_dataframe_timestamps",
    "find_common_time_range", "clip_to_common_range",
    # 会话打包
    "SessionPackage", "SessionMeta", "ModalityMeta",
]
