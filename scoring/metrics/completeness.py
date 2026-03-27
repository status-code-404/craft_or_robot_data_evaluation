"""
数据完整性评分
==============
评估 Session 中各模态数据的覆盖情况和跨模态时间对齐完整率。

评分公式：
    score = modality_coverage * 0.4 + alignment_rate * 0.6

    modality_coverage = 实际存在的期望模态数 / 期望模态总数
    alignment_rate    = 完整对齐的帧组数 / 总帧组数

    "完整对齐" = 在 tolerance_ms 内，所有期望模态都有对应文件的帧组

示例：
    期望模态：[lidar, video, pose, imu]
    实际存在：[lidar, video, imu]（缺少 pose）
    modality_coverage = 3/4 = 75%

    总帧组（以 lidar 为基准）：100 组
    完整包含 lidar+video+imu 的帧组：82 组
    alignment_rate = 82% （pose 已从分母中排除，因为不存在）
"""
from __future__ import annotations

import sys
import os
import types
import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

from .base import BaseMetric, MetricResult, FrameScore, make_status

if TYPE_CHECKING:
    from ..config import ScoringConfig


def _load_upload_modules():
    """手工加载 upload 子包（绕过有 bug 的 upload/__init__.py）"""
    homework_dir = str(Path(__file__).parent.parent.parent)
    if homework_dir not in sys.path:
        sys.path.insert(0, homework_dir)

    # 构造轻量包骨架
    for pkg_name in ["upload", "upload.naming"]:
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [os.path.join(homework_dir, pkg_name.replace(".", "/"))]
            pkg.__package__ = pkg_name
            sys.modules[pkg_name] = pkg

    def _load(mod_name, rel_path):
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        full_path = os.path.join(homework_dir, rel_path)
        spec = importlib.util.spec_from_file_location(mod_name, full_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("upload.standards",               "upload/standards.py")
    _load("upload.naming.validator",         "upload/naming/validator.py")
    _load("upload.naming.renamer",           "upload/naming/renamer.py")
    _load("upload.naming.timestamp_aligner", "upload/naming/timestamp_aligner.py")


class CompletenessMetric(BaseMetric):
    """
    数据完整性评分。

    检查：
    1. 期望模态是否都存在（配置中指定 expected_modalities）
    2. 各帧组是否在 tolerance_ms 内所有期望模态都有数据

    frame_scores：每个对齐帧组的完整性分（1.0=完整，<1=有缺失模态）
    """

    NAME = "completeness"
    DISPLAY_NAME = "数据完整性"
    DEFAULT_WEIGHT = 0.25

    def score(self, session_dir: str, config: "ScoringConfig") -> MetricResult:
        weight = self.get_weight(config)
        try:
            _load_upload_modules()
            from upload.naming.timestamp_aligner import TimestampAligner
        except Exception as e:
            return self._skip_result(f"无法加载对齐模块: {e}")

        aligner = TimestampAligner()
        try:
            aligner.load_session(session_dir)
        except Exception as e:
            return self._skip_result(f"扫描 session 目录失败: {e}")

        found_modalities = set(aligner.modalities)
        if not found_modalities:
            return self._skip_result("session 目录中无合规命名文件")

        expected = set(config.expected_modalities)
        # 只考虑实际存在的期望模态（不存在的不参与对齐完整率计算）
        active_expected = expected & found_modalities
        missing_expected = expected - found_modalities
        extra_modalities = found_modalities - expected

        # ── 子分 1：模态覆盖率 ──────────────────────────────────────
        if expected:
            modality_coverage = len(active_expected) / len(expected)
        else:
            modality_coverage = 1.0

        # ── 子分 2：时间对齐完整率 ──────────────────────────────────
        if active_expected:
            ref_mod = _pick_reference(aligner, list(active_expected))
            groups = aligner.align(
                tolerance_ms=config.completeness_tolerance_ms,
                reference_modality=ref_mod,
                required_modalities=list(active_expected),
            )
        else:
            groups = []

        total_groups   = len(groups)
        complete_groups = sum(1 for g in groups if _group_complete(g, active_expected))
        alignment_rate  = complete_groups / total_groups if total_groups > 0 else 1.0

        # ── 总分 ───────────────────────────────────────────────────
        raw_score = (modality_coverage * 0.4 + alignment_rate * 0.6) * 100
        score = round(raw_score, 1)

        # ── 帧级评分 ───────────────────────────────────────────────
        frame_scores: list[FrameScore] = []
        for i, g in enumerate(groups):
            present = set(g.frames.keys())
            group_complete_ratio = (
                len(present & active_expected) / len(active_expected)
                if active_expected else 1.0
            )
            frame_scores.append(FrameScore(
                frame_index=i,
                timestamp_ms=g.ref_ts_ms,
                score=round(group_complete_ratio * 100, 1),
                issues=[f"缺失模态: {m}" for m in (active_expected - present)],
            ))

        # ── 问题和建议 ─────────────────────────────────────────────
        issues: list[str] = []
        recommendations: list[str] = []

        if missing_expected:
            issues.append(f"期望模态缺失: {sorted(missing_expected)}")
            recommendations.append(f"补充以下模态的采集数据: {sorted(missing_expected)}")

        incomplete = total_groups - complete_groups
        if incomplete > 0:
            pct = incomplete / total_groups * 100 if total_groups else 0
            issues.append(f"{incomplete} 个帧组（{pct:.1f}%）存在模态缺失")
            if pct > 20:
                recommendations.append("检查传感器同步设置，减少跨模态时间偏差")

        summary = (
            f"模态覆盖 {modality_coverage*100:.0f}%"
            f"（{len(active_expected)}/{len(expected)} 种期望模态），"
            f"时间对齐完整率 {alignment_rate*100:.0f}%"
            f"（{complete_groups}/{total_groups} 帧组）"
        )

        return MetricResult(
            name=self.NAME,
            display_name=self.DISPLAY_NAME,
            score=score,
            weight=weight,
            status=make_status(score),
            summary=summary,
            frame_scores=frame_scores,
            issues=issues,
            recommendations=recommendations,
            details={
                "expected_modalities":  sorted(expected),
                "found_modalities":     sorted(found_modalities),
                "missing_modalities":   sorted(missing_expected),
                "extra_modalities":     sorted(extra_modalities),
                "modality_coverage":    round(modality_coverage, 3),
                "alignment_rate":       round(alignment_rate, 3),
                "total_groups":         total_groups,
                "complete_groups":      complete_groups,
                "reference_modality":   ref_mod if active_expected else "",
                "tolerance_ms":         config.completeness_tolerance_ms,
            },
        )


def _pick_reference(aligner, modalities: list[str]) -> str:
    """选帧数最多的模态作为参考"""
    return max(modalities, key=lambda m: aligner.frame_count(m))


def _group_complete(group, active_expected: set[str]) -> bool:
    """判断帧组是否包含所有期望模态"""
    return active_expected.issubset(set(group.frames.keys()))
