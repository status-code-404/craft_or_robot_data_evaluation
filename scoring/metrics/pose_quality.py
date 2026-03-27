"""位姿质量评分（四元数归一化 + 位置/姿态跳变检测）"""
from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np
from .base import BaseMetric, MetricResult, FrameScore, make_status
if TYPE_CHECKING:
    from ..config import ScoringConfig

_POSE_MODALITIES = {"pose", "traj"}
_POSE_EXTS = {".csv", ".json", ".yaml", ".txt"}


class PoseQualityMetric(BaseMetric):
    NAME = "pose_quality"
    DISPLAY_NAME = "位姿质量"
    DEFAULT_WEIGHT = 0.10

    def score(self, session_dir: str, config: "ScoringConfig") -> MetricResult:
        weight = self.get_weight(config)
        files = _find_pose_files(session_dir)
        if not files:
            return self._skip_result("未找到位姿数据（pose/traj 模态）")

        all_frame_scores: list[FrameScore] = []
        quat_invalid_total = jump_count_total = total_records = 0
        file_results = []

        for fpath in files:
            res = _score_pose_file(fpath, config)
            if res is None:
                continue
            qi, jc, tr, fscores, fdet = res
            quat_invalid_total += qi
            jump_count_total   += jc
            total_records      += tr
            all_frame_scores.extend(fscores)
            file_results.append(fdet)

        if total_records == 0:
            return self._skip_result("位姿文件均无法解析")

        quat_valid_ratio = 1.0 - quat_invalid_total / max(total_records, 1)
        jump_ratio       = jump_count_total / max(total_records - 1, 1)
        smoothness       = max(0.0, 1.0 - jump_ratio * 2)
        score = round((quat_valid_ratio * 0.5 + smoothness * 0.5) * 100, 1)

        issues, recs = [], []
        if quat_valid_ratio < 0.95:
            issues.append(f"{quat_invalid_total} 条位姿记录四元数未归一化")
            recs.append("检查位姿估计算法，确保输出四元数已归一化")
        if jump_ratio > 0.05:
            issues.append(f"{jump_count_total} 次位姿突变（跳变率 {jump_ratio*100:.1f}%）")
            recs.append("检查里程计/SLAM 算法的回环检测和轨迹平滑处理")

        summary = (
            f"位姿质量 {score} 分 | "
            f"四元数有效率={quat_valid_ratio*100:.0f}%  "
            f"位姿跳变率={jump_ratio*100:.1f}%"
        )
        return MetricResult(
            name=self.NAME, display_name=self.DISPLAY_NAME,
            score=score, weight=weight, status=make_status(score),
            summary=summary, frame_scores=all_frame_scores,
            issues=issues, recommendations=recs,
            details={
                "total_records":        total_records,
                "quat_invalid_count":   quat_invalid_total,
                "quat_valid_ratio":     round(quat_valid_ratio, 3),
                "jump_count":           jump_count_total,
                "jump_ratio":           round(jump_ratio, 3),
                "files":                file_results,
            },
        )


def _find_pose_files(session_dir: str) -> list[str]:
    result = []
    for entry in sorted(Path(session_dir).iterdir()):
        if not entry.is_file() or entry.suffix.lower() not in _POSE_EXTS:
            continue
        from upload.standards import parse_filename
        parsed = parse_filename(entry.name)
        if parsed and parsed["modality"] in _POSE_MODALITIES:
            result.append(str(entry))
        elif any(kw in entry.name.lower() for kw in ("pose", "traj", "odom")):
            result.append(str(entry))
    return result


def _score_pose_file(fpath, config):
    """返回 (quat_invalid, jump_count, total_records, frame_scores, detail) 或 None"""
    try:
        import pandas as pd
        df = pd.read_csv(fpath) if fpath.endswith((".csv", ".txt")) else pd.read_json(fpath)
    except Exception:
        return None
    if df.empty:
        return None

    cols = [c.lower() for c in df.columns]
    # 四元数列：qx qy qz qw
    quat_cols = [df.columns[i] for i, c in enumerate(cols) if c in ("qx", "qy", "qz", "qw")]
    # 位置列：x y z
    pos_cols  = [df.columns[i] for i, c in enumerate(cols) if c in ("x", "y", "z", "tx", "ty", "tz")]

    quat_invalid = 0
    if len(quat_cols) == 4:
        q = df[quat_cols].dropna().values.astype(float)
        norms = np.linalg.norm(q, axis=1)
        tol = config.pose_quat_norm_tolerance
        quat_invalid = int(np.sum(np.abs(norms - 1.0) > tol))

    jump_count = 0
    if len(pos_cols) >= 2:
        pos = df[pos_cols[:3]].dropna().values.astype(float)
        if len(pos) > 1:
            dists = np.sqrt(np.sum(np.diff(pos, axis=0)**2, axis=1))
            jump_count = int(np.sum(dists > config.pose_max_position_jump_m))

    total = len(df)
    # 帧级评分
    frame_scores = []
    for i in range(total):
        sc = 100.0
        issue_list = []
        if len(quat_cols) == 4:
            try:
                q_row = df[quat_cols].iloc[i].values.astype(float)
                norm = float(np.linalg.norm(q_row))
                if abs(norm - 1.0) > config.pose_quat_norm_tolerance:
                    sc -= 40.0
                    issue_list.append(f"四元数未归一化(norm={norm:.3f})")
            except Exception:
                pass
        frame_scores.append(FrameScore(
            frame_index=i, timestamp_ms=i * 50,
            score=max(0.0, round(sc, 1)), issues=issue_list,
        ))

    return quat_invalid, jump_count, total, frame_scores, {
        "file":    Path(fpath).name,
        "records": total,
        "has_quaternion": len(quat_cols) == 4,
        "has_position":   len(pos_cols) >= 2,
    }
