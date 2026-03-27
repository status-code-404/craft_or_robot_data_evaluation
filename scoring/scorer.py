"""
评分主入口
"""
from __future__ import annotations

import os
import sys
import time
import types
import importlib.util
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from .config import ScoringConfig, default_scoring_config
from .metrics.base import (
    MetricResult, ScoreReport, FrameScore,
    compute_overall_score, compute_grade,
)
from .metrics.completeness import CompletenessMetric
from .metrics.clarity import ClarityMetric
from .metrics.continuity import ContinuityMetric
from .metrics.sensor import SensorMetric
from .metrics.pose_quality import PoseQualityMetric
from .metrics.gait import GaitMetric
from .metrics.desensitize_check import DesensitizeCheckMetric

if TYPE_CHECKING:
    pass

_ALL_METRICS = [
    CompletenessMetric,
    ClarityMetric,
    ContinuityMetric,
    SensorMetric,
    PoseQualityMetric,
    GaitMetric,
    DesensitizeCheckMetric,
]


def _ensure_upload_importable():
    """确保 upload 包可被其他 metric 模块导入"""
    homework_dir = str(Path(__file__).parent.parent)
    if homework_dir not in sys.path:
        sys.path.insert(0, homework_dir)
    for pkg_name in ["upload", "upload.naming"]:
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [os.path.join(homework_dir, pkg_name.replace(".", "/"))]
            pkg.__package__ = pkg_name
            sys.modules[pkg_name] = pkg

    def _load(mod_name, rel_path):
        if mod_name in sys.modules:
            return
        full_path = os.path.join(homework_dir, rel_path)
        spec = importlib.util.spec_from_file_location(mod_name, full_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)

    _load("upload.standards",               "upload/standards.py")
    _load("upload.naming.validator",         "upload/naming/validator.py")
    _load("upload.naming.renamer",           "upload/naming/renamer.py")
    _load("upload.naming.timestamp_aligner", "upload/naming/timestamp_aligner.py")


class DataScorer:
    """
    多模态数据质量评分器。

    使用示例（代码）：
        from scoring.config import default_scoring_config
        from scoring.scorer import DataScorer
        from scoring.report import ReportGenerator

        cfg = default_scoring_config()
        scorer = DataScorer(cfg)
        report = scorer.score("/data/session_bot01_xxx")
        html_path = ReportGenerator().generate(report, "./output")
        print(f"报告已生成：{html_path}")

    快捷方式：
        html_path = scorer.score_and_report(session_dir, output_dir)

    CLI：
        python -m scoring.scorer --session /data/session --output ./output
    """

    def __init__(self, config: ScoringConfig | None = None) -> None:
        self._config = config or default_scoring_config()
        _ensure_upload_importable()

    def score(self, session_dir: str) -> ScoreReport:
        """
        对 Session 目录执行全量打分，返回 ScoreReport。
        各 metric 并行执行，单个 metric 失败不影响其他。
        """
        t0 = time.monotonic()
        session_dir = str(Path(session_dir).resolve())

        # 场景语义分析（在各 metric 并行打分之前执行）
        from .scene_analysis import SceneAnalyzer
        scene_ctx = SceneAnalyzer().analyze(session_dir, self._config)

        # 数据概览
        data_summary = self._summarize_session(session_dir)

        # 并行执行各 metric
        metric_results: list[MetricResult] = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                executor.submit(self._run_metric, cls, session_dir): cls.NAME
                for cls in _ALL_METRICS
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    result = MetricResult(
                        name=name, display_name=name,
                        score=-1, weight=0.0, status="skip",
                        summary=f"执行异常: {e}",
                    )
                metric_results.append(result)

        # 保证顺序一致（按 _ALL_METRICS 顺序）
        name_order = [cls.NAME for cls in _ALL_METRICS]
        metric_results.sort(key=lambda m: name_order.index(m.name) if m.name in name_order else 99)

        overall_score = compute_overall_score(metric_results)
        grade = compute_grade(overall_score)

        # 汇总建议
        all_recs = []
        for m in metric_results:
            for r in m.recommendations:
                if r not in all_recs:
                    all_recs.append(r)

        # 精简 frame_scores 缩略图（只保留最高/最低 N 帧）
        n_thumb = self._config.report_thumbnail_count
        for m in metric_results:
            if m.frame_scores:
                best_idx  = {f.frame_index for f in m.best_frames[:n_thumb]}
                worst_idx = {f.frame_index for f in m.worst_frames[:n_thumb]}
                keep_idx  = best_idx | worst_idx
                for f in m.frame_scores:
                    if f.frame_index not in keep_idx:
                        f.thumbnail_b64 = ""

        final_summary = _make_final_summary(overall_score, grade, metric_results)

        # 解析 robot_id / session_id
        robot_id, session_id = _parse_session_info(session_dir, data_summary)

        elapsed = round(time.monotonic() - t0, 2)
        data_summary["scoring_time_sec"] = elapsed

        return ScoreReport(
            session_dir=session_dir,
            robot_id=robot_id,
            session_id=session_id,
            generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            metrics=metric_results,
            overall_score=round(overall_score, 1),
            grade=grade,
            data_summary=data_summary,
            final_summary=final_summary,
            recommendations=all_recs,
            scene_context=scene_ctx,
        )

    def score_and_report(self, session_dir: str, output_dir: str) -> str:
        """
        执行打分并生成 HTML 报告，返回报告文件路径。

        示例：
            path = scorer.score_and_report("/data/session_bot01_xxx", "./reports")
            print(f"报告：{path}")
        """
        from .report import ReportGenerator
        report = self.score(session_dir)
        return ReportGenerator(self._config).generate(report, output_dir)

    def _run_metric(self, metric_cls, session_dir: str) -> MetricResult:
        metric = metric_cls()
        return metric.score(session_dir, self._config)

    def _summarize_session(self, session_dir: str) -> dict:
        """扫描 session 目录，统计各模态文件数量和时间范围"""
        summary: dict = {"modalities": {}, "total_files": 0, "session_dir": session_dir}
        all_ts: list[int] = []

        try:
            from upload.standards import parse_filename
            for entry in sorted(Path(session_dir).iterdir()):
                if not entry.is_file():
                    continue
                summary["total_files"] += 1
                parsed = parse_filename(entry.name)
                if parsed:
                    mod = parsed["modality"]
                    summary["modalities"][mod] = summary["modalities"].get(mod, 0) + 1
                    all_ts.append(parsed["start_ms"])
        except Exception:
            pass

        if all_ts:
            from upload.standards import ms_to_iso
            summary["time_start_ms"]  = min(all_ts)
            summary["time_end_ms"]    = max(all_ts)
            summary["duration_sec"]   = round((max(all_ts) - min(all_ts)) / 1000, 1)
            summary["time_start_iso"] = ms_to_iso(min(all_ts))
            summary["time_end_iso"]   = ms_to_iso(max(all_ts))
        return summary


def _parse_session_info(session_dir: str, data_summary: dict) -> tuple[str, str]:
    """从目录名或文件名中解析 robot_id 和 session_id"""
    from upload.standards import parse_filename
    dir_name = Path(session_dir).name
    # 目录格式：session_{robot_id}_{session_id}
    if dir_name.startswith("session_"):
        parts = dir_name[len("session_"):].split("_", 1)
        if len(parts) == 2:
            return parts[0], parts[1]
    # 从文件名中提取
    try:
        for entry in Path(session_dir).iterdir():
            parsed = parse_filename(entry.name)
            if parsed:
                return parsed["robot_id"], parsed["session_id"]
    except Exception:
        pass
    return "unknown", "unknown"


def _make_final_summary(score: float, grade: str, metrics: list[MetricResult]) -> str:
    grade_desc = {"A": "优秀", "B": "良好", "C": "一般", "D": "较差", "F": "不合格"}
    desc = grade_desc.get(grade, "")
    valid = [m for m in metrics if not m.is_skip]
    bad = [m for m in valid if m.status == "bad"]
    good = [m for m in valid if m.status == "good"]
    parts = [f"综合评分 {score:.1f} 分（{grade} 级，{desc}）。"]
    if good:
        parts.append(f"优秀维度：{', '.join(m.display_name for m in good)}。")
    if bad:
        parts.append(f"需重点改进：{', '.join(m.display_name for m in bad)}。")
    skipped = [m for m in metrics if m.is_skip]
    if skipped:
        parts.append(f"以下维度因数据缺失未评分：{', '.join(m.display_name for m in skipped)}。")
    return "".join(parts)


def _main():
    import argparse
    parser = argparse.ArgumentParser(description="数据质量打分 + HTML 报告生成")
    parser.add_argument("--session", required=True, help="Session 目录路径")
    parser.add_argument("--output",  required=True, help="报告输出目录")
    parser.add_argument("--config",  default="",    help="评分配置文件（.yaml）")
    args = parser.parse_args()

    from .config import load_scoring_config
    cfg = load_scoring_config(args.config) if args.config else default_scoring_config()

    scorer = DataScorer(cfg)
    html_path = scorer.score_and_report(args.session, args.output)
    print(f"报告已生成：{html_path}")


if __name__ == "__main__":
    _main()
