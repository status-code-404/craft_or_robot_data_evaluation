"""
抽象基类 + 数据模型
所有数据清洗模块必须继承 BaseDataCleaner 并实现三个抽象方法
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
from enum import Enum
import time


# ─────────────────────────────────────────────────────────────────
# 枚举：支持的数据类型
# ─────────────────────────────────────────────────────────────────

class DataType(str, Enum):
    VIDEO        = "video"         # RGB 视频
    POINT_CLOUD  = "point_cloud"   # 激光雷达点云
    TRAJECTORY   = "trajectory"    # 运动轨迹（位置时序）
    POSE         = "pose"          # 6DOF 位姿（位置+姿态）
    IMU          = "imu"           # 惯性测量单元
    DEPTH        = "depth"         # 深度图
    RGB_DEPTH    = "rgb_depth"     # RGB-D 配对数据（目录）
    AUDIO        = "audio"         # 音频/麦克风
    GPS          = "gps"           # GPS 轨迹
    FORCE_TORQUE = "force_torque"  # 力矩传感器
    LIDAR_SCAN   = "lidar_scan"    # 激光雷达原始扫描（Velodyne bin）
    UNKNOWN      = "unknown"       # 未识别类型


class CleanStatus(str, Enum):
    SUCCESS   = "success"    # 清洗完成，数据可用
    PARTIAL   = "partial"    # 部分清洗，存在问题但可继续
    FAILED    = "failed"     # 清洗失败，数据不可用
    SKIPPED   = "skipped"    # 跳过（文件为空或格式无法处理）


# ─────────────────────────────────────────────────────────────────
# 数据模型
# ─────────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    """validate() 的返回值：文件是否可被该 Cleaner 处理"""
    is_valid: bool
    data_type: DataType
    reason: str = ""                    # 不合法时说明原因
    detected_format: str = ""          # 具体格式，如 "pcd_binary", "tum_trajectory"
    file_size_mb: float = 0.0
    estimated_duration_sec: Optional[float] = None   # 视频/轨迹的时长估算


@dataclass
class CleanIssue:
    """单条清洗问题记录"""
    severity: str        # "critical" / "warning" / "info"
    code: str            # 机器可读的问题码，如 "MISSING_TIMESTAMPS"
    description: str
    count: int = 1       # 问题出现次数（如：修复了多少个NaN点）
    auto_fixed: bool = False  # 是否已自动修复


@dataclass
class CleanResult:
    """clean() 的返回值：清洗结果 + 报告"""
    status: CleanStatus
    data_type: DataType
    input_path: str
    output_path: str                     # 清洗后数据的存储路径
    issues: list[CleanIssue] = field(default_factory=list)

    # 通用统计
    original_size_mb: float = 0.0
    cleaned_size_mb: float = 0.0
    processing_time_sec: float = 0.0
    records_before: Optional[int] = None   # 清洗前记录数（帧/点/行）
    records_after:  Optional[int] = None   # 清洗后记录数

    # 数据类型特有的元数据（由各 Cleaner 填写）
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_issue(self, severity: str, code: str, description: str,
                  count: int = 1, auto_fixed: bool = False):
        self.issues.append(CleanIssue(severity, code, description, count, auto_fixed))

    @property
    def critical_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "critical")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")


# ─────────────────────────────────────────────────────────────────
# 抽象基类：所有 Cleaner 必须继承此类
# ─────────────────────────────────────────────────────────────────

class BaseDataCleaner(ABC):
    """
    数据清洗模块基类。

    实现步骤：
        1. 继承此类
        2. 设置 DATA_TYPE 和 SUPPORTED_EXTENSIONS
        3. 实现 validate(), clean(), get_metadata() 三个方法
        4. 使用 @DataTypeRegistry.register 装饰器注册（或手动调用 registry.register()）

    示例（自定义点云格式）：
        @DataTypeRegistry.register
        class MyCustomLidarCleaner(BaseDataCleaner):
            DATA_TYPE = DataType.POINT_CLOUD
            SUPPORTED_EXTENSIONS = [".mylidar"]

            def validate(self, file_path): ...
            def clean(self, file_path, output_dir, config): ...
            def get_metadata(self, file_path): ...
    """

    # 子类必须覆盖这两个类属性
    DATA_TYPE: DataType = DataType.UNKNOWN
    SUPPORTED_EXTENSIONS: list[str] = []       # 如 [".pcd", ".ply"]
    DISPLAY_NAME: str = ""                     # 人类可读名称，如 "激光雷达点云"
    DESCRIPTION: str = ""                      # 简短描述

    @abstractmethod
    def validate(self, file_path: str) -> ValidationResult:
        """
        验证文件是否符合该数据类型的格式要求。
        应该快速完成（不做完整解析），主要检查：
        - 文件头/魔数
        - 必要字段是否存在
        - 基本格式合法性
        """

    @abstractmethod
    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        """
        执行数据清洗，将清洗后的数据保存到 output_dir。
        config 为该数据类型的清洗配置，如阈值、插值方法等。

        清洗完成后必须填写 CleanResult 的所有关键字段。
        """

    @abstractmethod
    def get_metadata(self, file_path: str) -> dict[str, Any]:
        """
        提取数据元数据（不修改数据本身）。
        用于上传管理器建立索引，以及质量评估阶段使用。
        """

    # ── 可选覆盖的辅助方法 ──────────────────────────────────────────

    def can_handle(self, file_path: str) -> bool:
        """快速判断是否能处理该文件（基于扩展名）"""
        import os
        ext = os.path.splitext(file_path)[1].lower()
        return ext in [e.lower() for e in self.SUPPORTED_EXTENSIONS]

    def default_config(self) -> dict:
        """返回该清洗模块的默认配置"""
        return {}

    def _make_output_path(self, file_path: str, output_dir: str) -> str:
        """生成输出文件路径（同名，放在 output_dir 下）"""
        import os
        filename = os.path.basename(file_path)
        return os.path.join(output_dir, filename)

    def _start_timer(self) -> float:
        return time.monotonic()

    def _elapsed(self, start: float) -> float:
        return round(time.monotonic() - start, 3)
