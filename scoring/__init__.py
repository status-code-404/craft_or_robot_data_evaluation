"""
scoring — 多模态数据质量评分模块
=================================
快捷导入：
    from scoring import DataScorer, ReportGenerator, default_scoring_config
"""
from .config import ScoringConfig, default_scoring_config, load_scoring_config
from .scorer import DataScorer
from .report import ReportGenerator

__all__ = [
    "ScoringConfig",
    "default_scoring_config",
    "load_scoring_config",
    "DataScorer",
    "ReportGenerator",
]
