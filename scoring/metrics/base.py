"""
打分模块数据模型
================
FrameScore    — 单帧/单时刻的评分记录
MetricResult  — 单个指标的评分结果（含帧级明细）
ScoreReport   — 整个 Session 的综合评估报告
BaseMetric    — 所有评分指标的抽象基类
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import ScoringConfig
    from ..scene_analysis import SceneContext


# ─────────────────────────────────────────────────────────────────
# 帧级评分
# ─────────────────────────────────────────────────────────────────

@dataclass
class FrameScore:
    """
    单帧/单时刻的评分记录。

    用于连续数据（视频、轨迹、IMU），记录每一帧/时刻的质量得分，
    供报告展示折线图和最高/最低帧。

    score 范围：0-100
    thumbnail_b64：base64 JPEG，仅视频帧有值（用于报告中展示缩略图）
    """
    frame_index: int              # 帧序号（0-based）
    timestamp_ms: int             # UTC 毫秒时间戳
    score: float                  # 0-100
    issues: list[str] = field(default_factory=list)
    thumbnail_b64: str = ""       # base64 JPEG 缩略图（空 = 无图）


# ─────────────────────────────────────────────────────────────────
# 单指标评分结果
# ─────────────────────────────────────────────────────────────────

@dataclass
class MetricResult:
    """
    单个评分指标的完整结果。

    score = -1 表示该指标无数据可评，在总分计算中跳过（status="skip"）。

    details 字段存放 metric-specific 的细节数据，如：
        clarity: {"mean_variance": 150.3, "blurry_frames": 12}
        sensor:  {"gap_count": 0, "anomaly_count": 3}
    """
    name: str                     # 内部名称：clarity / continuity / gait / ...
    display_name: str             # 显示名称：清晰度 / 动作连贯度 / ...
    score: float                  # 0-100，或 -1（跳过）
    weight: float                 # 配置中的权重
    status: str                   # "good" | "warning" | "bad" | "skip"
    summary: str                  # 一句话结论
    details: dict[str, Any] = field(default_factory=dict)
    frame_scores: list[FrameScore] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    @property
    def is_skip(self) -> bool:
        return self.score < 0 or self.status == "skip"

    @property
    def best_frames(self) -> list[FrameScore]:
        """按 score 降序的前 N 帧（有缩略图的优先）"""
        scored = [f for f in self.frame_scores if f.score >= 0]
        return sorted(scored, key=lambda f: -f.score)

    @property
    def worst_frames(self) -> list[FrameScore]:
        """按 score 升序的前 N 帧"""
        scored = [f for f in self.frame_scores if f.score >= 0]
        return sorted(scored, key=lambda f: f.score)


def make_status(score: float) -> str:
    """根据分数返回状态标签"""
    if score < 0:
        return "skip"
    if score >= 75:
        return "good"
    if score >= 50:
        return "warning"
    return "bad"


# ─────────────────────────────────────────────────────────────────
# 综合评估报告
# ─────────────────────────────────────────────────────────────────

@dataclass
class ScoreReport:
    """
    整个 Session 的综合质量评估报告。

    overall_score = 各有效 metric 的加权平均分（忽略 skip）
    grade 对应：A≥90 / B≥75 / C≥60 / D≥45 / F<45
    """
    session_dir: str
    robot_id: str
    session_id: str
    generated_at: str
    metrics: list[MetricResult]
    overall_score: float          # 加权总分（0-100）
    grade: str                    # A / B / C / D / F
    data_summary: dict            # 模态统计（文件数、时间范围等）
    final_summary: str            # 一段话综合结论
    recommendations: list[str]    # 去重后的全局建议
    scene_context: "SceneContext | None" = field(default=None)  # 场景语义分析结果

    @property
    def scored_metrics(self) -> list[MetricResult]:
        return [m for m in self.metrics if not m.is_skip]

    @property
    def skipped_metrics(self) -> list[MetricResult]:
        return [m for m in self.metrics if m.is_skip]


def compute_grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 75:
        return "B"
    if score >= 60:
        return "C"
    if score >= 45:
        return "D"
    return "F"


def compute_overall_score(metrics: list[MetricResult]) -> float:
    """
    计算加权总分，跳过 score=-1 的 metric，对权重归一化。
    """
    valid = [m for m in metrics if not m.is_skip]
    if not valid:
        return 0.0
    total_weight = sum(m.weight for m in valid)
    if total_weight == 0:
        return 0.0
    return sum(m.score * m.weight for m in valid) / total_weight


# ─────────────────────────────────────────────────────────────────
# 抽象基类
# ─────────────────────────────────────────────────────────────────

class BaseMetric(ABC):
    """
    所有评分指标的抽象基类。

    子类需声明 NAME / DISPLAY_NAME / DEFAULT_WEIGHT，
    并实现 score(session_dir, config) → MetricResult。

    示例（自定义指标）：
        class MyMetric(BaseMetric):
            NAME = "my_metric"
            DISPLAY_NAME = "自定义指标"
            DEFAULT_WEIGHT = 0.10

            def score(self, session_dir, config):
                # ... 计算逻辑 ...
                return MetricResult(
                    name=self.NAME,
                    display_name=self.DISPLAY_NAME,
                    score=85.0,
                    weight=config.weights.get(self.NAME, self.DEFAULT_WEIGHT),
                    status=make_status(85.0),
                    summary="自定义指标评分良好",
                )
    """

    NAME: str = ""
    DISPLAY_NAME: str = ""
    DEFAULT_WEIGHT: float = 0.0

    def get_weight(self, config: "ScoringConfig") -> float:
        return config.weights.get(self.NAME, self.DEFAULT_WEIGHT)

    @abstractmethod
    def score(self, session_dir: str, config: "ScoringConfig") -> MetricResult:
        """
        对 session_dir 中的相关文件评分。

        参数：
            session_dir: Session 目录路径（包含命名合规的多模态文件）
            config:      ScoringConfig 配置

        返回：
            MetricResult（score=-1 表示无此类型数据，跳过）
        """

    def _skip_result(self, reason: str) -> MetricResult:
        """快速返回跳过结果（无此类型数据时使用）"""
        return MetricResult(
            name=self.NAME,
            display_name=self.DISPLAY_NAME,
            score=-1,
            weight=self.DEFAULT_WEIGHT,
            status="skip",
            summary=f"跳过：{reason}",
        )
