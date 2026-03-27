"""
非合规文件批量重命名工具
========================
将不符合命名规范的文件批量重命名为标准格式：
    {robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}.{ext}

支持三种时间戳推断策略：
    extract   : 从原文件名中提取数字时间戳（支持 ms/s/ns 三种精度）
    mtime     : 使用文件系统的修改时间（mtime）
    sequential: 用户指定起始时间戳 + 固定帧间隔顺序分配

自动推断模态（可手动覆盖）：
    .pcd .ply .bin .las → lidar
    .mp4 .avi .mkv .mov → video
    .png .tiff .npy     → depth（或 rgb，需手动指定）
    等，见 EXT_TO_MODALITY

使用示例：
    from upload.naming.renamer import batch_rename, RenameStrategy

    # 预览重命名结果（dry_run=True，不实际改名）
    candidates = batch_rename(
        dir_path  = "/data/raw_lidar",
        robot_id  = "bot01",
        session_id= "20260327T103000",
        modality  = "lidar",          # 可省略，按扩展名自动推断
        strategy  = RenameStrategy.EXTRACT_OR_MTIME,
        dry_run   = True,
    )
    for c in candidates:
        status = "✓" if c.new_name else "✗ 无法推断"
        print(f"  {status} {c.old_name}  →  {c.new_name or '(跳过)'}  [{c.strategy_used}]")

    # 确认无误后正式执行
    batch_rename(..., dry_run=False)

    # sequential 策略（已知 10Hz 采集，从指定时间戳开始）
    batch_rename(
        dir_path      = "/data/raw_lidar",
        robot_id      = "bot01",
        session_id    = "20260327T103000",
        modality      = "lidar",
        strategy      = RenameStrategy.SEQUENTIAL,
        start_ms      = 1711533000000,
        interval_ms   = 100,          # 10 Hz
        dry_run       = False,
    )
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from ..standards import (
    MODALITY_NAMES, TS_MIN_MS, TS_MAX_MS,
    make_filename, ms_to_session_id,
)
from .validator import MODALITY_EXTENSIONS, validate_file


# ─────────────────────────────────────────────────────────────────
# 扩展名 → 默认模态（自动推断）
# ─────────────────────────────────────────────────────────────────

EXT_TO_MODALITY: dict[str, str] = {
    ".mp4": "video", ".avi": "video", ".mkv": "video", ".mov": "video", ".bag": "video",
    ".pcd": "lidar", ".ply": "lidar", ".las": "lidar", ".xyz": "lidar",
    ".tum": "traj",  ".kitti": "traj",
    ".wav": "audio", ".mp3": "audio", ".flac": "audio",
    ".nmea": "gps",
}

# .bin / .csv / .json / .txt / .png 等可能对应多种模态，需手动指定
AMBIGUOUS_EXTS: set[str] = {".bin", ".csv", ".json", ".txt", ".png", ".tiff", ".tif", ".npy"}


# ─────────────────────────────────────────────────────────────────
# 时间戳推断：从文件名数字串中提取
# ─────────────────────────────────────────────────────────────────

# 匹配连续数字串
_NUM_RE = re.compile(r"\d+")

# 纳秒 → ms（ROS2 常见）
_NS_DIGITS = 19
# 秒级 → ms
_S_DIGITS  = 10
# ms 级
_MS_DIGITS = 13


def _extract_ts_from_name(stem: str) -> Optional[int]:
    """
    从文件名主干中提取时间戳（ms）。
    策略：扫描所有数字串，按位数判断精度，取第一个落在合法范围内的。

    支持的格式（示例）：
        frame_1711533000123_0001   → ms 直接使用
        lidar_1711533000.123       → 小数秒（stem 去掉扩展名后 1711533000.123 → ×1000）
        1711533000123456789_scan   → ns，除以 1_000_000
        000001_1711533000          → 10 位秒 → ×1000
    """
    # 先尝试从文件名中找小数秒（如 1711533000.123）
    dec_match = re.search(r"(\d{10})\.(\d{1,9})", stem)
    if dec_match:
        sec = int(dec_match.group(1))
        frac_str = dec_match.group(2).ljust(3, "0")[:3]  # 取毫秒部分
        ts = sec * 1000 + int(frac_str)
        if TS_MIN_MS <= ts <= TS_MAX_MS:
            return ts

    # 扫描所有纯数字串
    nums = _NUM_RE.findall(stem)
    for num_str in nums:
        n = len(num_str)
        val = int(num_str)
        if n == _NS_DIGITS:
            ts = val // 1_000_000           # ns → ms
        elif n == _MS_DIGITS:
            ts = val                        # 直接是 ms
        elif n == _S_DIGITS:
            ts = val * 1000                 # s → ms
        else:
            continue
        if TS_MIN_MS <= ts <= TS_MAX_MS:
            return ts

    return None


def _mtime_ms(path: str) -> int:
    """获取文件 mtime（ms）"""
    return int(os.path.getmtime(path) * 1000)


# ─────────────────────────────────────────────────────────────────
# 数据模型
# ─────────────────────────────────────────────────────────────────

class RenameStrategy(str, Enum):
    EXTRACT_OR_MTIME = "extract_or_mtime"  # 先从文件名提取，失败则用 mtime
    EXTRACT_ONLY     = "extract_only"      # 仅从文件名提取，失败则跳过
    MTIME            = "mtime"             # 强制使用 mtime
    SEQUENTIAL       = "sequential"        # 顺序分配（需提供 start_ms + interval_ms）


@dataclass
class RenameCandidate:
    """一个待重命名的文件记录"""
    old_path: str                  # 原完整路径
    old_name: str                  # 原文件名
    new_name: Optional[str]        # 目标文件名（None = 无法推断，跳过）
    new_path: Optional[str]        # 目标完整路径
    strategy_used: str             # 实际使用的推断策略描述
    inferred_ts_ms: Optional[int]  # 推断出的时间戳
    skipped: bool = False          # True = 此文件被跳过（已合规 / 无法推断）
    skip_reason: str = ""


# ─────────────────────────────────────────────────────────────────
# 核心函数
# ─────────────────────────────────────────────────────────────────

def batch_rename(
    dir_path: str,
    robot_id: str,
    session_id: str,
    modality: Optional[str] = None,
    strategy: RenameStrategy = RenameStrategy.EXTRACT_OR_MTIME,
    start_ms: Optional[int] = None,
    interval_ms: Optional[int] = None,
    extensions: Optional[set[str]] = None,
    skip_valid: bool = True,
    dry_run: bool = True,
) -> list[RenameCandidate]:
    """
    批量重命名目录内的文件为标准命名格式。

    参数：
        dir_path    : 目标目录路径
        robot_id    : 机器人 ID（如 "bot01"）
        session_id  : Session ID（如 "20260327T103000"），可用 ms_to_session_id() 生成
        modality    : 模态简称（如 "lidar"），None = 按扩展名自动推断
        strategy    : 时间戳推断策略（见 RenameStrategy）
        start_ms    : SEQUENTIAL 策略的起始时间戳（ms）
        interval_ms : SEQUENTIAL 策略的帧间隔（ms），如 100 = 10Hz
        extensions  : 仅处理这些扩展名，None = 处理所有文件
        skip_valid  : 已合规的文件直接跳过（True）
        dry_run     : True = 仅预览，不实际改名

    返回：
        RenameCandidate 列表（包含跳过的文件）

    示例：
        # 预览
        candidates = batch_rename("/data/raw_lidar", "bot01", "20260327T103000",
                                  modality="lidar", dry_run=True)
        print(f"可重命名: {sum(1 for c in candidates if not c.skipped)} 个")

        # 执行（sequential，30fps 视频帧）
        batch_rename("/data/frames", "bot01", "20260327T103000",
                     modality="video", strategy=RenameStrategy.SEQUENTIAL,
                     start_ms=1711533000000, interval_ms=33, dry_run=False)
    """
    if strategy == RenameStrategy.SEQUENTIAL:
        if start_ms is None or interval_ms is None:
            raise ValueError("SEQUENTIAL 策略必须提供 start_ms 和 interval_ms")

    candidates: list[RenameCandidate] = []
    # 按文件名排序，保证 index 分配稳定
    files = sorted(Path(dir_path).iterdir(), key=lambda p: p.name)
    # 每种模态独立维护 index 计数器
    index_counters: dict[str, int] = {}
    seq_counter = 0

    for entry in files:
        if not entry.is_file():
            continue
        if extensions and entry.suffix.lower() not in extensions:
            continue

        path_str  = str(entry)
        filename  = entry.name
        stem      = entry.stem
        ext       = entry.suffix.lower()

        # 已经合规？
        if skip_valid and validate_file(filename).is_valid:
            candidates.append(RenameCandidate(
                old_path=path_str, old_name=filename,
                new_name=None, new_path=None,
                strategy_used="skip（已合规）",
                inferred_ts_ms=None, skipped=True,
                skip_reason="文件名已符合命名规范",
            ))
            continue

        # 推断模态
        resolved_modality = modality
        if resolved_modality is None:
            resolved_modality = EXT_TO_MODALITY.get(ext)
            if resolved_modality is None:
                if ext in AMBIGUOUS_EXTS:
                    candidates.append(RenameCandidate(
                        old_path=path_str, old_name=filename,
                        new_name=None, new_path=None,
                        strategy_used="skip（模态不确定）",
                        inferred_ts_ms=None, skipped=True,
                        skip_reason=f"扩展名 '{ext}' 对应多种模态，请手动指定 modality 参数",
                    ))
                    continue
                resolved_modality = "raw"

        # 推断时间戳
        ts_ms: Optional[int] = None
        used_strategy = ""

        if strategy == RenameStrategy.SEQUENTIAL:
            ts_ms = start_ms + seq_counter * interval_ms
            seq_counter += 1
            used_strategy = f"sequential(start={start_ms}, interval={interval_ms}ms)"

        elif strategy in (RenameStrategy.EXTRACT_OR_MTIME, RenameStrategy.EXTRACT_ONLY, RenameStrategy.MTIME):
            if strategy != RenameStrategy.MTIME:
                ts_ms = _extract_ts_from_name(stem)
                if ts_ms is not None:
                    used_strategy = f"extract（从文件名 '{stem}' 提取）"

            if ts_ms is None:
                if strategy == RenameStrategy.EXTRACT_ONLY:
                    candidates.append(RenameCandidate(
                        old_path=path_str, old_name=filename,
                        new_name=None, new_path=None,
                        strategy_used="skip（无法提取时间戳）",
                        inferred_ts_ms=None, skipped=True,
                        skip_reason="文件名中未找到合法时间戳，且策略为 extract_only",
                    ))
                    continue
                ts_ms = _mtime_ms(path_str)
                used_strategy = f"mtime（{ts_ms}ms）"

        # 分配 index
        idx_key = resolved_modality
        index_counters[idx_key] = index_counters.get(idx_key, 0) + 1
        idx = index_counters[idx_key]

        # 生成新文件名
        new_name = make_filename(robot_id, session_id, resolved_modality, idx, ts_ms, ext)
        new_path = os.path.join(dir_path, new_name)

        candidates.append(RenameCandidate(
            old_path=path_str, old_name=filename,
            new_name=new_name, new_path=new_path,
            strategy_used=used_strategy,
            inferred_ts_ms=ts_ms, skipped=False,
        ))

        if not dry_run:
            os.rename(path_str, new_path)

    return candidates


def rename_summary(candidates: list[RenameCandidate]) -> str:
    """打印 batch_rename 结果的摘要"""
    total    = len(candidates)
    renamed  = sum(1 for c in candidates if not c.skipped and c.new_name)
    skipped  = sum(1 for c in candidates if c.skipped)
    lines = [
        f"总文件数: {total}  可重命名: {renamed}  跳过: {skipped}",
        "",
    ]
    for c in candidates:
        if c.skipped:
            lines.append(f"  ~ {c.old_name:<50} [{c.skip_reason}]")
        else:
            lines.append(f"  ✓ {c.old_name:<50} →  {c.new_name}")
            lines.append(f"      策略: {c.strategy_used}")
    return "\n".join(lines)
