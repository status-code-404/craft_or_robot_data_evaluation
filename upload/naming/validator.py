"""
文件命名合规校验器
==================
检查文件名是否符合标准命名规范：
    {robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}.{ext}

    robot_id  : 小写字母/数字/下划线，1~16 字符，如 bot01
    session_id: YYYYMMDDTHHMMSS（UTC），如 20260327T103000
    modality  : 数据模态简称（见 MODALITY_EXTENSIONS）
    index     : 6 位补零序号，如 000001
    start_ms  : 13 位 UTC 毫秒时间戳
    ext       : 文件扩展名

使用示例：
    from upload.naming.validator import validate_file, validate_session_dir

    # 校验单个文件名
    r = validate_file("bot01_20260327T103000_lidar_000001_1711533000123.pcd")
    print(r.is_valid, r.errors)

    # 校验整个 session 目录
    report = validate_session_dir("/data/session_bot01_20260327T103000")
    print(report.summary())

    # 只检查不合规的文件
    for r in report.invalid_results:
        print(r.filename, r.errors)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..standards import (
    FILENAME_PATTERN, MODALITY_NAMES,
    ROBOT_ID_PATTERN, SESSION_ID_PATTERN,
    TS_MIN_MS, TS_MAX_MS,
    parse_filename, ms_to_iso,
)

# ─────────────────────────────────────────────────────────────────
# 常量：合法模态 & 各模态允许的扩展名
# ─────────────────────────────────────────────────────────────────

VALID_MODALITIES: set[str] = set(MODALITY_NAMES.values())

# 每种模态建议的扩展名（非强制，不匹配只产生 warning）
MODALITY_EXTENSIONS: dict[str, set[str]] = {
    "video": {".mp4", ".avi", ".mkv", ".mov", ".bag"},
    "lidar": {".pcd", ".ply", ".bin", ".xyz", ".las"},
    "traj":  {".csv", ".txt", ".tum", ".kitti"},
    "pose":  {".json", ".yaml", ".csv", ".txt"},
    "imu":   {".csv", ".json", ".txt"},
    "depth": {".png", ".tiff", ".tif", ".npy", ".bin"},
    "rgbd":  {".zip", ".bag", ".tar"},
    "audio": {".wav", ".mp3", ".flac", ".pcm"},
    "gps":   {".csv", ".nmea", ".txt"},
    "ft":    {".csv", ".json"},
    "scan":  {".bin", ".pcd"},
    "raw":   set(),   # 任意扩展名均可
}


# ─────────────────────────────────────────────────────────────────
# 数据模型
# ─────────────────────────────────────────────────────────────────

@dataclass
class FileValidationResult:
    """单文件命名校验结果"""
    path: str                          # 完整路径（或传入的字符串）
    filename: str                      # 纯文件名
    is_valid: bool
    errors: list[str] = field(default_factory=list)      # 不合规（必须修复）
    warnings: list[str] = field(default_factory=list)    # 建议项（不影响合规性）
    parsed: Optional[dict] = None      # parse_filename() 解析结果（合规时有值）


@dataclass
class SessionValidationReport:
    """Session 目录整体校验报告"""
    session_dir: str
    total_files: int = 0
    valid_files: int = 0
    invalid_files: int = 0
    results: list[FileValidationResult] = field(default_factory=list)
    modality_counts: dict[str, int] = field(default_factory=dict)
    timestamp_range: Optional[tuple[int, int]] = None   # (min_ms, max_ms)

    @property
    def pass_rate(self) -> float:
        return self.valid_files / self.total_files if self.total_files else 0.0

    @property
    def invalid_results(self) -> list[FileValidationResult]:
        return [r for r in self.results if not r.is_valid]

    def summary(self) -> str:
        lines = [
            f"Session 目录 : {self.session_dir}",
            f"文件总数     : {self.total_files}",
            f"合规         : {self.valid_files} ({self.pass_rate:.1%})",
            f"不合规       : {self.invalid_files}",
        ]
        if self.modality_counts:
            dist = "  ".join(f"{k}×{v}" for k, v in sorted(self.modality_counts.items()))
            lines.append(f"模态分布     : {dist}")
        if self.timestamp_range:
            lo, hi = self.timestamp_range
            lines.append(f"时间范围     : {ms_to_iso(lo)}  ~  {ms_to_iso(hi)}")
            lines.append(f"总时长       : {(hi - lo) / 1000:.3f} s")
        if self.invalid_files:
            lines.append(f"\n不合规文件（前 10 条）：")
            for r in self.invalid_results[:10]:
                lines.append(f"  ✗ {r.filename}")
                for e in r.errors:
                    lines.append(f"      ERROR   {e}")
                for w in r.warnings:
                    lines.append(f"      WARNING {w}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────
# 校验函数
# ─────────────────────────────────────────────────────────────────

def validate_file(path_or_name: str) -> FileValidationResult:
    """
    校验单个文件名是否符合命名规范。

    参数可以是完整路径或纯文件名，校验只针对文件名本身（不读取文件内容）。

    示例：
        r = validate_file("bot01_20260327T103000_lidar_000001_1711533000123.pcd")
        assert r.is_valid
        assert r.parsed["modality"] == "lidar"
        assert r.parsed["start_ms"] == 1711533000123

        r = validate_file("frame_001.png")
        assert not r.is_valid
        assert "不符合格式" in r.errors[0]
    """
    filename = os.path.basename(path_or_name)
    errors: list[str] = []
    warnings: list[str] = []

    parsed = parse_filename(filename)
    if parsed is None:
        errors.append(
            "文件名不符合格式：{robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}.{ext}  "
            f"（实际：'{filename}'）"
        )
        return FileValidationResult(path_or_name, filename, False, errors, warnings, None)

    # 校验 robot_id
    if not ROBOT_ID_PATTERN.match(parsed["robot_id"]):
        errors.append(
            f"robot_id='{parsed['robot_id']}' 格式错误：仅允许小写字母/数字/下划线，长度 1~16"
        )

    # 校验 session_id
    if not SESSION_ID_PATTERN.match(parsed["session_id"]):
        errors.append(
            f"session_id='{parsed['session_id']}' 格式错误：应为 YYYYMMDDTHHMMSS（UTC）"
        )

    # 校验 modality
    if parsed["modality"] not in VALID_MODALITIES:
        errors.append(
            f"modality='{parsed['modality']}' 未知，合法值：{sorted(VALID_MODALITIES)}"
        )

    # 校验时间戳范围
    ts = parsed["start_ms"]
    if not (TS_MIN_MS <= ts <= TS_MAX_MS):
        errors.append(
            f"start_ms={ts} 超出合法范围 [{TS_MIN_MS}, {TS_MAX_MS}]"
            f"（对应 2000-01-01 ~ 2100-01-01 UTC）"
        )

    # 校验扩展名与模态是否常见搭配（warning 级）
    modality = parsed["modality"]
    ext = parsed["ext"].lower()
    allowed_exts = MODALITY_EXTENSIONS.get(modality, set())
    if allowed_exts and ext not in allowed_exts:
        warnings.append(
            f"扩展名 '{ext}' 与模态 '{modality}' 不是常见组合，"
            f"建议扩展名：{sorted(allowed_exts)}"
        )

    is_valid = len(errors) == 0
    return FileValidationResult(path_or_name, filename, is_valid, errors, warnings, parsed)


def validate_session_dir(
    session_dir: str,
    extensions: Optional[set[str]] = None,
    recursive: bool = False,
) -> SessionValidationReport:
    """
    校验 Session 目录下所有文件的命名合规性。

    参数：
        session_dir : Session 目录路径
        extensions  : 仅校验这些扩展名（如 {'.pcd', '.mp4'}），None = 校验所有文件
        recursive   : 是否递归子目录（默认 False，Session 目录通常为扁平结构）

    示例：
        report = validate_session_dir("/data/session_bot01_20260327T103000")
        print(report.summary())

        # 只看视频和点云
        report = validate_session_dir("/data/session", extensions={".mp4", ".pcd"})
        if report.invalid_files > 0:
            print("存在不合规文件，建议先用 renamer 批量重命名")
    """
    report = SessionValidationReport(session_dir=session_dir)
    all_timestamps: list[int] = []

    root = Path(session_dir)
    file_iter = root.rglob("*") if recursive else root.iterdir()

    for entry in sorted(file_iter):
        if not entry.is_file():
            continue
        if extensions and entry.suffix.lower() not in extensions:
            continue

        report.total_files += 1
        result = validate_file(str(entry))
        report.results.append(result)

        if result.is_valid:
            report.valid_files += 1
            mod = result.parsed["modality"]
            report.modality_counts[mod] = report.modality_counts.get(mod, 0) + 1
            all_timestamps.append(result.parsed["start_ms"])
        else:
            report.invalid_files += 1

    if all_timestamps:
        report.timestamp_range = (min(all_timestamps), max(all_timestamps))

    return report
