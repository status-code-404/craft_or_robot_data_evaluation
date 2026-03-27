"""
MCAP 格式时空对齐输出
======================
将 TimestampAligner 对齐结果写入 MCAP 文件（机器人数据标准格式）。

MCAP 特性：
  - 支持多通道（每种模态一个 channel，topic = /{modality}）
  - 按时间戳严格排序写入
  - 支持 lz4 / zstd 压缩
  - 可在 Foxglove Studio 直接可视化

写入策略：
  - 小文件（<= embed_size_limit_kb）：内容直接内嵌 JSON 消息体（base64 for binary）
  - 大文件（PCD / MP4 / 深度图）：仅存储引用路径，避免 MCAP 体积膨胀

Schema（统一 JSON）：
  {
    "timestamp_ms": 1711533000123,
    "modality":     "lidar",
    "filename":     "bot01_xxx_lidar_000001_1711533000123.pcd",
    "file_path":    "/data/session/...",
    "offset_ms":    5.0,
    "data":         "<base64>",   // 小文件时有此字段
    "embedded":     true          // 是否内嵌数据
  }

安装依赖：
    pip install mcap

使用示例：
    from upload.naming.timestamp_aligner import TimestampAligner
    from preprocess.align.mcap_writer import McapAlignWriter
    from preprocess.config import McapConfig

    aligner = TimestampAligner()
    aligner.load_session("/data/session_bot01_xxx")
    groups = aligner.align(tolerance_ms=100)

    writer = McapAlignWriter(config=McapConfig(compression="lz4"))
    result = writer.write(groups, output_path="./aligned/session.mcap")
    print(f"已写入 {result['message_count']} 条消息 → {result['output_path']}")
"""
from __future__ import annotations

import base64
import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...upload.naming.timestamp_aligner import AlignedGroup
    from ..config import McapConfig


# JSON Schema 定义（MCAP 注册用）
_FRAME_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "timestamp_ms": {"type": "integer"},
        "modality":     {"type": "string"},
        "filename":     {"type": "string"},
        "file_path":    {"type": "string"},
        "offset_ms":    {"type": "number"},
        "embedded":     {"type": "boolean"},
        "data":         {"type": "string", "contentEncoding": "base64"},
    },
    "required": ["timestamp_ms", "modality", "filename", "file_path"],
}).encode()


class McapAlignWriter:
    """
    MCAP 格式时空对齐写入器。

    每种模态注册一个独立 channel（topic = /{modality}）。
    消息按 log_time（纳秒）严格升序写入。

    示例：
        writer = McapAlignWriter(McapConfig(compression="lz4"))
        result = writer.write(groups, "./output/aligned.mcap")
    """

    def __init__(self, config: "McapConfig") -> None:
        self._config = config

    def write(
        self,
        groups: "list[AlignedGroup]",
        output_path: str,
    ) -> dict:
        """
        将对齐帧组写入 MCAP 文件。

        参数：
            groups:       TimestampAligner.align() 返回的对齐帧组列表
            output_path:  输出 .mcap 文件路径

        返回：
            dict 包含：output_path, message_count, channel_count, file_size_mb

        异常：
            ImportError: mcap 包未安装
        """
        try:
            from mcap.writer import Writer
            from mcap.well_known import SchemaEncoding, MessageEncoding
        except ImportError:
            raise ImportError(
                "MCAP 输出需要 mcap 包：pip install mcap\n"
                "如果只需要帧包模式，请在配置中设置 align.mode: frame_bundle"
            )

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # 收集所有涉及的模态
        all_modalities: set[str] = set()
        for g in groups:
            all_modalities.update(g.frames.keys())

        message_count = 0

        with open(output_path, "wb") as f:
            writer = Writer(f)
            writer.start(
                profile=self._config.profile,
                library="preprocess.align.mcap_writer",
            )

            # 注册 Schema（所有模态共用一个 JSON schema）
            schema_id = writer.register_schema(
                name="RobotDataFrame",
                encoding=SchemaEncoding.JSONSchema,
                data=_FRAME_SCHEMA,
            )

            # 注册每种模态的 Channel
            channel_map: dict[str, int] = {}
            for mod in sorted(all_modalities):
                ch_id = writer.register_channel(
                    topic=f"/{mod}",
                    message_encoding=MessageEncoding.JSON,
                    schema_id=schema_id,
                    metadata={"modality": mod},
                )
                channel_map[mod] = ch_id

            # 收集所有消息（按时间戳排序后写入）
            messages: list[tuple[int, int, bytes]] = []  # (log_time_ns, channel_id, data)

            for group in groups:
                for mod, frame_entry in group.frames.items():
                    ch_id = channel_map[mod]
                    ts_ns = frame_entry.timestamp_ms * 1_000_000  # ms → ns

                    msg_dict: dict = {
                        "timestamp_ms": frame_entry.timestamp_ms,
                        "modality":     mod,
                        "filename":     frame_entry.filename,
                        "file_path":    frame_entry.path,
                        "offset_ms":    abs(frame_entry.timestamp_ms - group.ref_ts_ms),
                        "embedded":     False,
                    }

                    # 小文件内嵌
                    if self._config.embed_small_files:
                        size_kb = _file_size_kb(frame_entry.path)
                        if size_kb <= self._config.embed_size_limit_kb:
                            b64 = _read_base64(frame_entry.path)
                            if b64:
                                msg_dict["data"] = b64
                                msg_dict["embedded"] = True

                    data = json.dumps(msg_dict, ensure_ascii=False).encode("utf-8")
                    messages.append((ts_ns, ch_id, data))

            # 严格按时间戳排序写入（MCAP 要求单调递增）
            messages.sort(key=lambda m: m[0])
            for ts_ns, ch_id, data in messages:
                writer.add_message(
                    channel_id=ch_id,
                    log_time=ts_ns,
                    data=data,
                    publish_time=ts_ns,
                )
                message_count += 1

            writer.finish()

        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        return {
            "output_path":   output_path,
            "message_count": message_count,
            "channel_count": len(channel_map),
            "group_count":   len(groups),
            "file_size_mb":  round(file_size_mb, 2),
        }


# ─────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────

def _file_size_kb(path: str) -> float:
    try:
        return os.path.getsize(path) / 1024
    except OSError:
        return float("inf")


def _read_base64(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    except OSError:
        return None
