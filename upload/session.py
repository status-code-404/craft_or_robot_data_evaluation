"""
多模态数据会话包（Session Package）
=====================================
将一次机器人采集过程中的所有模态数据
统一命名、归一化时间戳、打包为标准目录结构：

    session_{robot_id}_{session_id}/
    ├── meta.json                          # 会话元数据
    ├── video/
    │   └── bot01_20260327T103000_video_000001_1711533000000.mp4
    ├── lidar/
    │   └── bot01_20260327T103000_lidar_000001_1711533000123.xyz
    ├── imu/
    │   └── bot01_20260327T103000_imu_000001_1711533000000.csv
    ├── pose/
    │   └── bot01_20260327T103000_pose_000001_1711533000000.csv
    └── traj/
        └── bot01_20260327T103000_traj_000001_1711533000000.csv
"""
from __future__ import annotations
import os
import json
import shutil
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from standards import (
    TIMESTAMP_COLUMN, MODALITY_NAMES,
    now_ms, ms_to_iso, ms_to_session_id, make_filename,
    validate_robot_id, make_session_dir,
)
from normalizer import (
    TimestampNormalizer, normalize_dataframe_timestamps,
    find_common_time_range, TsFormat, detect_column_format,
)
from base_cleaner import DataType


# ─────────────────────────────────────────────────────────────────
# 会话元数据 Schema
# ─────────────────────────────────────────────────────────────────

@dataclass
class ModalityMeta:
    """单个模态的元数据"""
    modality:         str
    data_type:        str
    file_count:       int
    files:            list[str]          # 标准化后的文件名列表
    start_ms:         int                # 该模态数据起始时间
    end_ms:           int                # 该模态数据结束时间
    duration_sec:     float
    original_files:   list[str]          # 原始文件名（用于溯源）
    ts_format_source: str                # 原始时间戳格式


@dataclass
class SessionMeta:
    """会话元数据（序列化为 meta.json）"""
    robot_id:       str
    session_id:     str                  # YYYYMMDDTHHMMSS UTC
    session_ms:     int                  # 会话起始 ms 时间戳
    created_at:     str                  # ISO 8601
    modalities:     list[ModalityMeta]   # 各模态信息
    common_start_ms:  Optional[int] = None
    common_end_ms:    Optional[int] = None
    common_duration_sec: Optional[float] = None
    total_files:    int = 0
    notes:          str = ""

    def to_json(self, indent: int = 2) -> str:
        def _serial(obj):
            if isinstance(obj, ModalityMeta):
                return asdict(obj)
            return str(obj)
        return json.dumps(asdict(self), ensure_ascii=False,
                          indent=indent, default=_serial)


# ─────────────────────────────────────────────────────────────────
# 会话包构建器
# ─────────────────────────────────────────────────────────────────

class SessionPackage:
    """
    多模态数据会话打包器。

    典型用法：
        pkg = SessionPackage(robot_id="bot01", output_base="./sessions")
        pkg.add("video.mp4",      DataType.VIDEO)
        pkg.add("scan.pcd",       DataType.POINT_CLOUD)
        pkg.add("imu_data.csv",   DataType.IMU,        base_ms=pkg.session_ms)
        pkg.add("traj.tum",       DataType.TRAJECTORY)
        meta = pkg.build()
        print(meta.to_json())
    """

    def __init__(
        self,
        robot_id:    str,
        output_base: str = "./sessions",
        session_ms:  int | None = None,
        notes:       str = "",
    ):
        ok, err = validate_robot_id(robot_id)
        if not ok:
            raise ValueError(err)

        self.robot_id   = robot_id
        self.session_ms = session_ms or now_ms()
        self.session_id = ms_to_session_id(self.session_ms)
        self.notes      = notes

        self._output_base = Path(output_base)
        self._session_dir = self._output_base / make_session_dir(robot_id, self.session_id)

        # 待打包的文件列表：(file_path, DataType, base_ms_override)
        self._pending: list[tuple[str, DataType, int | None]] = []

    def add(
        self,
        file_path:    str,
        data_type:    DataType,
        base_ms:      int | None = None,
    ) -> "SessionPackage":
        """
        添加一个文件到会话包。

        Args:
            file_path:  原始文件路径
            data_type:  数据类型
            base_ms:    相对时间格式的基准（ms）。
                        若该文件内时间戳为相对时间，必须提供。
                        推荐传入 pkg.session_ms。

        Returns:
            self（支持链式调用）
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        self._pending.append((str(file_path), data_type, base_ms))
        return self

    def build(self, copy_files: bool = True) -> SessionMeta:
        """
        执行打包：
          1. 为每个文件生成标准名
          2. 归一化 CSV/JSON 内部时间戳列
          3. 复制/移动文件到标准目录结构
          4. 生成 meta.json

        Args:
            copy_files: True = 复制（保留原文件），False = 移动

        Returns:
            SessionMeta（同时写入 meta.json）
        """
        self._session_dir.mkdir(parents=True, exist_ok=True)
        modality_metas: list[ModalityMeta] = []
        modality_counters: dict[str, int] = {}

        # 用于后续计算公共时间范围的 {modality: (start_ms, end_ms)}
        time_ranges: dict[str, tuple[int, int]] = {}

        for file_path, data_type, base_ms_override in self._pending:
            modality = MODALITY_NAMES.get(data_type.value, "raw")
            idx = modality_counters.get(modality, 0) + 1
            modality_counters[modality] = idx

            # 解析文件内部时间戳，获取 start_ms 和 end_ms
            start_ms, end_ms, ts_fmt_name = self._extract_time_range(
                file_path, data_type, base_ms_override
            )
            if start_ms is None:
                start_ms = self.session_ms  # fallback

            # 生成标准文件名
            ext = os.path.splitext(file_path)[1].lower()
            # 对表格数据（csv/json）：归一化后保存
            if ext in (".csv", ".json") and data_type in (
                DataType.TRAJECTORY, DataType.POSE, DataType.IMU,
                DataType.GPS, DataType.FORCE_TORQUE,
            ):
                out_name, start_ms, end_ms = self._normalize_and_save(
                    file_path, data_type, modality, idx, base_ms_override
                )
                ts_fmt_name = "normalized_to_unix_ms"
            else:
                out_name = make_filename(
                    self.robot_id, self.session_id, modality,
                    idx, start_ms, ext
                )
                # 目标目录
                target_dir = self._session_dir / modality
                target_dir.mkdir(exist_ok=True)
                target_path = target_dir / out_name
                if copy_files:
                    shutil.copy2(file_path, target_path)
                else:
                    shutil.move(file_path, target_path)

            duration = (end_ms - start_ms) / 1000 if (end_ms and start_ms) else 0.0
            if end_ms:
                time_ranges[modality] = (start_ms, end_ms)

            modality_metas.append(ModalityMeta(
                modality=modality,
                data_type=data_type.value,
                file_count=1,
                files=[out_name],
                start_ms=start_ms,
                end_ms=end_ms or start_ms,
                duration_sec=round(duration, 3),
                original_files=[os.path.basename(file_path)],
                ts_format_source=ts_fmt_name,
            ))

        # 合并同模态的 meta
        merged = self._merge_modality_metas(modality_metas)

        # 计算公共时间范围
        common_start = common_end = common_dur = None
        if len(time_ranges) >= 2:
            try:
                common_start = max(v[0] for v in time_ranges.values())
                common_end   = min(v[1] for v in time_ranges.values())
                if common_start < common_end:
                    common_dur = round((common_end - common_start) / 1000, 3)
                else:
                    common_start = common_end = common_dur = None
            except Exception:
                pass

        meta = SessionMeta(
            robot_id=self.robot_id,
            session_id=self.session_id,
            session_ms=self.session_ms,
            created_at=ms_to_iso(now_ms()),
            modalities=merged,
            common_start_ms=common_start,
            common_end_ms=common_end,
            common_duration_sec=common_dur,
            total_files=sum(m.file_count for m in merged),
            notes=self.notes,
        )

        meta_path = self._session_dir / "meta.json"
        meta_path.write_text(meta.to_json(), encoding="utf-8")
        print(f"[Session] 打包完成 → {self._session_dir}")
        print(f"  模态: {[m.modality for m in merged]}")
        print(f"  文件总数: {meta.total_files}")
        if common_start:
            print(f"  公共时间范围: {ms_to_iso(common_start)} ~ {ms_to_iso(common_end)}")
            print(f"  公共时长: {common_dur}s")

        return meta

    # ── 内部工具 ────────────────────────────────────────────────────

    def _extract_time_range(
        self, file_path: str, data_type: DataType, base_ms: int | None
    ) -> tuple[int | None, int | None, str]:
        """从文件中提取起止时间戳（ms）"""
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext in (".csv", ".json"):
                if ext == ".json":
                    with open(file_path) as f:
                        data = json.load(f)
                    df = pd.DataFrame(data if isinstance(data, list) else [data])
                else:
                    df = pd.read_csv(file_path)

                # 找时间戳列
                ts_col = next(
                    (c for c in ["timestamp", "time", "ts", "t", "timestamp_ms"]
                     if c in df.columns),
                    df.columns[0] if len(df.columns) > 0 else None
                )
                if ts_col is None or len(df) == 0:
                    return None, None, "no_timestamp"

                fmt_result = detect_column_format(df[ts_col])
                norm = TimestampNormalizer(base_ms=base_ms or self.session_ms)
                ts_ms = norm.normalize_column(df[ts_col], fmt_result.fmt)
                return int(ts_ms.min()), int(ts_ms.max()), fmt_result.fmt.value

        except Exception:
            pass
        return self.session_ms, None, "unknown"

    def _normalize_and_save(
        self, file_path: str, data_type: DataType,
        modality: str, idx: int, base_ms: int | None
    ) -> tuple[str, int, int]:
        """归一化 CSV/JSON 时间戳并保存到标准目录，返回 (文件名, start_ms, end_ms)"""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".json":
            with open(file_path) as f:
                data = json.load(f)
            df = pd.DataFrame(data if isinstance(data, list) else [data])
        else:
            df = pd.read_csv(file_path)

        df, _, fmt = normalize_dataframe_timestamps(
            df, base_ms=base_ms or self.session_ms
        )

        start_ms = int(df[TIMESTAMP_COLUMN].min())
        end_ms   = int(df[TIMESTAMP_COLUMN].max())

        out_name = make_filename(
            self.robot_id, self.session_id, modality, idx, start_ms, ".csv"
        )
        target_dir = self._session_dir / modality
        target_dir.mkdir(exist_ok=True)
        df.to_csv(target_dir / out_name, index=False)
        return out_name, start_ms, end_ms

    @staticmethod
    def _merge_modality_metas(metas: list[ModalityMeta]) -> list[ModalityMeta]:
        """将同一模态的多个文件合并为一条记录"""
        merged: dict[str, ModalityMeta] = {}
        for m in metas:
            if m.modality not in merged:
                merged[m.modality] = ModalityMeta(**asdict(m))
            else:
                existing = merged[m.modality]
                existing.file_count    += 1
                existing.files         += m.files
                existing.original_files += m.original_files
                existing.start_ms       = min(existing.start_ms, m.start_ms)
                existing.end_ms         = max(existing.end_ms, m.end_ms)
                existing.duration_sec   = (existing.end_ms - existing.start_ms) / 1000
        return list(merged.values())

    @property
    def session_dir(self) -> Path:
        return self._session_dir
