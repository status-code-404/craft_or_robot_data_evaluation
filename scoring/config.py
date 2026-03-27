"""
打分模块配置
============
通过 YAML 文件或代码直接覆盖评分权重和阈值。

使用示例：
    from scoring.config import default_scoring_config, load_scoring_config

    # 默认配置
    cfg = default_scoring_config()

    # 从 YAML 加载
    cfg = load_scoring_config("scoring_config.yaml")

    # 修改期望模态
    cfg.expected_modalities = ["lidar", "video", "imu"]
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any


# ─────────────────────────────────────────────────────────────────
# 配置 dataclass
# ─────────────────────────────────────────────────────────────────

@dataclass
class ScoringConfig:
    """
    打分模块顶层配置。

    weights 中的各 metric 权重不需要归一化（内部自动处理）。
    不在 weights 中的 metric 使用该 metric 的 DEFAULT_WEIGHT。
    """

    # ── 期望的数据模态（用于完整性评分）────────────────────────────
    expected_modalities: list[str] = field(
        default_factory=lambda: ["lidar", "video", "pose", "imu"]
    )

    # ── 各 metric 权重 ───────────────────────────────────────────
    weights: dict[str, float] = field(default_factory=lambda: {
        "clarity":      0.20,
        "continuity":   0.20,
        "gait":         0.10,
        "completeness": 0.25,
        "sensor":       0.15,
        "pose_quality": 0.10,
    })

    # ── 清晰度 ──────────────────────────────────────────────────
    clarity_blur_threshold: float = 100.0    # Laplacian 方差低于此值 = 模糊帧
    clarity_sample_fps: float = 1.0          # 视频采样帧率（帧/秒）
    clarity_max_frames: int = 500            # 单视频最多采样帧数

    # ── 动作连贯度 ──────────────────────────────────────────────
    continuity_jump_threshold: float = 30.0  # 光流突变阈值（像素/帧）

    # ── 数据完整性 ──────────────────────────────────────────────
    completeness_tolerance_ms: int = 100     # 跨模态时间对齐容差

    # ── 传感器质量 ──────────────────────────────────────────────
    sensor_gap_threshold_ms: int = 500       # 时间戳缺口阈值
    sensor_anomaly_sigma: float = 3.0        # IQR 异常值检测系数

    # ── 位姿质量 ────────────────────────────────────────────────
    pose_max_position_jump_m: float = 1.0    # 单帧位置跳变上限（米）
    pose_max_angle_jump_deg: float = 30.0    # 单帧姿态跳变上限（度）
    pose_quat_norm_tolerance: float = 0.05   # 四元数模偏差容忍值

    # ── 步态 ─────────────────────────────────────────────────────
    gait_sample_fps: float = 5.0             # 步态分析采样帧率
    gait_confidence_threshold: float = 0.45  # MediaPipe 置信度阈值

    # ── HTML 报告 ────────────────────────────────────────────────
    report_thumbnail_count: int = 3          # 最高/最低各展示 N 帧
    report_thumbnail_width: int = 160        # 缩略图宽度（像素）
    report_thumbnail_height: int = 90        # 缩略图高度（像素）
    report_title: str = "机器人数据质量报告"


# ─────────────────────────────────────────────────────────────────
# 工厂函数
# ─────────────────────────────────────────────────────────────────

def default_scoring_config() -> ScoringConfig:
    """返回默认配置"""
    return ScoringConfig()


def load_scoring_config(path: str) -> ScoringConfig:
    """
    从 YAML 文件加载配置，支持 ${ENV_VAR} 展开。
    缺失字段自动使用默认值。
    """
    try:
        import yaml
    except ImportError:
        raise ImportError("需要 PyYAML：pip install PyYAML")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    raw = _expand_env(raw)
    scoring_dict = raw.get("scoring", raw)  # 支持顶层或 scoring: 嵌套

    cfg = ScoringConfig()
    for k, v in scoring_dict.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def save_scoring_config(cfg: ScoringConfig, path: str) -> None:
    """将配置序列化为 YAML 模板"""
    try:
        import yaml
    except ImportError:
        raise ImportError("需要 PyYAML：pip install PyYAML")
    import dataclasses
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump({"scoring": dataclasses.asdict(cfg)},
                  f, allow_unicode=True, default_flow_style=False, sort_keys=False)


_ENV_RE = re.compile(r"\$\{([^}]+)\}")


def _expand_env(obj: Any) -> Any:
    if isinstance(obj, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    return obj
