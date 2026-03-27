"""
多模态时间戳对齐器
==================
将不同模态的单帧文件按时间戳进行最近邻对齐，输出对齐后的帧组。

核心概念：
    FrameEntry   — 一个文件的基本信息（路径、模态、时间戳、序号）
    AlignedGroup — 一组对齐的多模态帧（以某个参考时间戳为中心）
    TimestampAligner — 对齐器主类

对齐算法：
    1. 扫描 Session 目录，解析所有合规文件的时间戳
    2. 选定参考模态（reference_modality，默认选时间戳最多的模态）
    3. 对参考模态的每个时间戳，在其他模态中找 |Δt| ≤ tolerance_ms 的最近邻帧
    4. 未找到匹配的模态标记为 missing

使用示例：
    from upload.naming.timestamp_aligner import TimestampAligner

    aligner = TimestampAligner()
    aligner.load_session("/data/session_bot01_20260327T103000")

    # 查看各模态时间戳统计
    print(aligner.stats())

    # 以 lidar 为基准，100ms 容差对齐
    groups = aligner.align(tolerance_ms=100, reference_modality="lidar")

    # 遍历对齐结果
    for g in groups:
        lidar_file = g.frames.get("lidar")
        video_file = g.frames.get("video")
        print(f"t={g.ref_ts_ms}ms  lidar={lidar_file and lidar_file.filename}  "
              f"video={video_file and video_file.filename}  missing={g.missing}")

    # 打印汇总报告
    print(aligner.alignment_report(groups))

    # 导出对齐清单（CSV）
    aligner.export_csv(groups, "/data/alignment.csv")
"""
from __future__ import annotations

import bisect
import csv
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..standards import parse_filename, ms_to_iso
from .validator import validate_session_dir


# ─────────────────────────────────────────────────────────────────
# 数据模型
# ─────────────────────────────────────────────────────────────────

@dataclass
class FrameEntry:
    """Session 目录中单个文件的时间信息"""
    path: str            # 完整路径
    filename: str        # 纯文件名
    modality: str        # 模态简称（如 "lidar"）
    timestamp_ms: int    # UTC ms 时间戳（来自文件名 start_ms 字段）
    index: int           # 文件名中的序号
    robot_id: str
    session_id: str


@dataclass
class AlignedGroup:
    """一组对齐的多模态帧"""
    ref_ts_ms: int                              # 参考时间戳（来自参考模态）
    frames: dict[str, FrameEntry]               # modality → FrameEntry（已匹配）
    missing: list[str] = field(default_factory=list)   # 未找到匹配的模态列表
    max_offset_ms: float = 0.0                  # 所有匹配帧中最大时间偏差（ms）

    @property
    def is_complete(self) -> bool:
        """所有期望模态都有匹配帧"""
        return len(self.missing) == 0

    def offsets(self) -> dict[str, float]:
        """各模态相对于参考时间戳的偏差（ms）"""
        return {
            mod: abs(entry.timestamp_ms - self.ref_ts_ms)
            for mod, entry in self.frames.items()
        }


# ─────────────────────────────────────────────────────────────────
# 对齐器
# ─────────────────────────────────────────────────────────────────

class TimestampAligner:
    """
    多模态时间戳对齐器。

    典型使用流程：
        aligner = TimestampAligner()
        aligner.load_session("/data/session_bot01_20260327T103000")
        groups = aligner.align(tolerance_ms=50, reference_modality="lidar")
        print(aligner.alignment_report(groups))
    """

    def __init__(self) -> None:
        # modality → 按时间戳排序的 FrameEntry 列表
        self._frames: dict[str, list[FrameEntry]] = {}
        self._session_dir: str = ""

    # ── 加载 ────────────────────────────────────────────────────────

    def load_session(self, session_dir: str, validate: bool = False) -> None:
        """
        扫描 Session 目录，加载所有合规命名文件的时间戳信息。

        参数：
            session_dir : Session 目录路径
            validate    : True = 先校验命名合规性，打印报告（不影响加载）

        示例：
            aligner = TimestampAligner()
            aligner.load_session("/data/session_bot01_20260327T103000")
            print(aligner.stats())
        """
        self._session_dir = session_dir
        self._frames.clear()

        if validate:
            report = validate_session_dir(session_dir)
            print(report.summary())
            print()

        for entry in sorted(Path(session_dir).iterdir()):
            if not entry.is_file():
                continue
            parsed = parse_filename(entry.name)
            if parsed is None:
                continue  # 跳过不合规文件

            fe = FrameEntry(
                path=str(entry),
                filename=entry.name,
                modality=parsed["modality"],
                timestamp_ms=parsed["start_ms"],
                index=parsed["index"],
                robot_id=parsed["robot_id"],
                session_id=parsed["session_id"],
            )
            self._frames.setdefault(parsed["modality"], []).append(fe)

        # 按时间戳排序
        for mod in self._frames:
            self._frames[mod].sort(key=lambda f: f.timestamp_ms)

    def add_file(self, file_path: str) -> bool:
        """
        手动添加单个文件（无需重新扫描目录）。
        返回 True = 添加成功（文件名合规），False = 跳过。
        """
        parsed = parse_filename(os.path.basename(file_path))
        if parsed is None:
            return False
        fe = FrameEntry(
            path=file_path,
            filename=os.path.basename(file_path),
            modality=parsed["modality"],
            timestamp_ms=parsed["start_ms"],
            index=parsed["index"],
            robot_id=parsed["robot_id"],
            session_id=parsed["session_id"],
        )
        lst = self._frames.setdefault(parsed["modality"], [])
        # 插入到正确位置（保持有序）
        bisect.insort(lst, fe, key=lambda f: f.timestamp_ms)
        return True

    # ── 查询工具 ─────────────────────────────────────────────────────

    @property
    def modalities(self) -> list[str]:
        """已加载的模态列表，按帧数降序"""
        return sorted(self._frames.keys(), key=lambda m: -len(self._frames[m]))

    def frame_count(self, modality: str) -> int:
        return len(self._frames.get(modality, []))

    def stats(self) -> str:
        """各模态时间戳统计摘要"""
        if not self._frames:
            return "（未加载任何文件，请先调用 load_session()）"
        lines = [f"Session: {self._session_dir}", ""]
        for mod in self.modalities:
            frames = self._frames[mod]
            n = len(frames)
            if n == 0:
                continue
            ts_list = [f.timestamp_ms for f in frames]
            lo, hi = ts_list[0], ts_list[-1]
            duration_s = (hi - lo) / 1000
            avg_hz = (n - 1) / duration_s if duration_s > 0 and n > 1 else 0.0
            lines.append(
                f"  {mod:<8} {n:>5} 帧  "
                f"{ms_to_iso(lo)} ~ {ms_to_iso(hi)}  "
                f"时长={duration_s:.1f}s  约 {avg_hz:.1f} Hz"
            )
        return "\n".join(lines)

    # ── 核心对齐 ─────────────────────────────────────────────────────

    def align(
        self,
        tolerance_ms: float = 100.0,
        reference_modality: Optional[str] = None,
        required_modalities: Optional[list[str]] = None,
    ) -> list[AlignedGroup]:
        """
        执行多模态时间戳最近邻对齐。

        参数：
            tolerance_ms        : 最大允许时间偏差（ms），超过则标记为 missing
            reference_modality  : 以哪种模态的时间戳为基准（None = 自动选帧数最多的）
            required_modalities : 期望参与对齐的模态列表（None = 所有已加载模态）

        返回：
            按时间戳排序的 AlignedGroup 列表

        示例：
            # 以 lidar 为基准，允许视频/IMU 有最多 50ms 偏差
            groups = aligner.align(tolerance_ms=50, reference_modality="lidar")

            # 只对齐 lidar + video（忽略其他模态）
            groups = aligner.align(required_modalities=["lidar", "video"])

            # 查看完整对齐率
            complete = sum(1 for g in groups if g.is_complete)
            print(f"完整对齐: {complete}/{len(groups)}")
        """
        if not self._frames:
            return []

        # 确定参考模态
        ref_mod = reference_modality
        if ref_mod is None or ref_mod not in self._frames:
            ref_mod = self.modalities[0]   # 帧数最多的模态

        # 确定需要对齐的其他模态
        other_mods = required_modalities or list(self._frames.keys())
        other_mods = [m for m in other_mods if m != ref_mod and m in self._frames]

        groups: list[AlignedGroup] = []

        for ref_frame in self._frames[ref_mod]:
            ref_ts = ref_frame.timestamp_ms
            group = AlignedGroup(ref_ts_ms=ref_ts, frames={ref_mod: ref_frame})
            max_off = 0.0

            for mod in other_mods:
                nearest, offset = self._nearest(mod, ref_ts)
                if nearest is not None and offset <= tolerance_ms:
                    group.frames[mod] = nearest
                    max_off = max(max_off, offset)
                else:
                    group.missing.append(mod)

            group.max_offset_ms = max_off
            groups.append(group)

        return groups

    def _nearest(self, modality: str, ts_ms: int) -> tuple[Optional[FrameEntry], float]:
        """
        在指定模态的时间戳列表中找最近邻帧。
        返回 (FrameEntry | None, 偏差ms)
        """
        frames = self._frames.get(modality, [])
        if not frames:
            return None, float("inf")

        timestamps = [f.timestamp_ms for f in frames]
        idx = bisect.bisect_left(timestamps, ts_ms)

        candidates: list[FrameEntry] = []
        if 0 <= idx < len(frames):
            candidates.append(frames[idx])
        if idx - 1 >= 0:
            candidates.append(frames[idx - 1])

        best = min(candidates, key=lambda f: abs(f.timestamp_ms - ts_ms))
        offset = abs(best.timestamp_ms - ts_ms)
        return best, float(offset)

    # ── 报告 & 导出 ──────────────────────────────────────────────────

    def alignment_report(
        self,
        groups: list[AlignedGroup],
        show_missing_detail: bool = True,
    ) -> str:
        """
        生成对齐结果文字报告。

        示例：
            groups = aligner.align(tolerance_ms=100)
            print(aligner.alignment_report(groups))
        """
        if not groups:
            return "（没有对齐结果）"

        total      = len(groups)
        complete   = sum(1 for g in groups if g.is_complete)
        incomplete = total - complete
        all_mods   = sorted({m for g in groups for m in g.frames} |
                            {m for g in groups for m in g.missing})

        # 各模态命中率
        hit_counts = {m: 0 for m in all_mods}
        for g in groups:
            for m in g.frames:
                hit_counts[m] += 1

        # 时间偏差分析
        all_offsets = [g.max_offset_ms for g in groups if g.max_offset_ms > 0]
        avg_off = sum(all_offsets) / len(all_offsets) if all_offsets else 0.0
        max_off = max(all_offsets) if all_offsets else 0.0

        lines = [
            "═" * 60,
            "多模态时间戳对齐报告",
            "═" * 60,
            f"总帧组数    : {total}",
            f"完整对齐    : {complete} ({complete/total:.1%})",
            f"不完整对齐  : {incomplete} ({incomplete/total:.1%})",
            f"平均最大偏差: {avg_off:.1f} ms",
            f"最大偏差    : {max_off:.1f} ms",
            "",
            "各模态命中率：",
        ]
        for mod in all_mods:
            cnt = hit_counts.get(mod, 0)
            pct = cnt / total if total else 0
            lines.append(f"  {mod:<10} {cnt:>5}/{total}  ({pct:.1%})")

        if show_missing_detail and incomplete > 0:
            from collections import Counter
            miss_counter: Counter = Counter()
            for g in groups:
                for m in g.missing:
                    miss_counter[m] += 1
            lines.append("")
            lines.append("缺失模态统计：")
            for mod, cnt in miss_counter.most_common():
                lines.append(f"  {mod:<10} 缺失 {cnt} 帧")

        lines.append("═" * 60)
        return "\n".join(lines)

    def export_csv(self, groups: list[AlignedGroup], output_path: str) -> None:
        """
        将对齐结果导出为 CSV 文件。

        CSV 列：ref_ts_ms, ref_ts_iso, {modality}_file, {modality}_offset_ms, missing

        示例：
            aligner.export_csv(groups, "/data/alignment.csv")
        """
        all_mods = sorted({m for g in groups for m in list(g.frames.keys()) + g.missing})

        fieldnames = ["ref_ts_ms", "ref_ts_iso"]
        for mod in all_mods:
            fieldnames.append(f"{mod}_file")
            fieldnames.append(f"{mod}_offset_ms")
        fieldnames.append("missing")
        fieldnames.append("is_complete")

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for g in groups:
                row: dict = {
                    "ref_ts_ms":  g.ref_ts_ms,
                    "ref_ts_iso": ms_to_iso(g.ref_ts_ms),
                    "missing":    "|".join(g.missing),
                    "is_complete": "1" if g.is_complete else "0",
                }
                for mod in all_mods:
                    if mod in g.frames:
                        fe = g.frames[mod]
                        row[f"{mod}_file"]      = fe.filename
                        row[f"{mod}_offset_ms"] = abs(fe.timestamp_ms - g.ref_ts_ms)
                    else:
                        row[f"{mod}_file"]      = ""
                        row[f"{mod}_offset_ms"] = ""
                writer.writerow(row)

    def filter_complete(self, groups: list[AlignedGroup]) -> list[AlignedGroup]:
        """仅保留所有模态均有匹配的完整帧组"""
        return [g for g in groups if g.is_complete]

    def filter_by_modality(
        self,
        groups: list[AlignedGroup],
        required: list[str],
    ) -> list[AlignedGroup]:
        """仅保留指定模态均有匹配的帧组"""
        return [g for g in groups if all(m in g.frames for m in required)]
