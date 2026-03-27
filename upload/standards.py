"""
数据命名与时间戳统一规范
========================

【核心原则】
  所有时间戳统一为：UTC 毫秒级 Unix 时间戳（int64）
  所有文件名遵循：{robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}.{ext}

【时间戳规范】
  存储格式：int64，13 位，单位 ms，基准 UTC 1970-01-01 00:00:00.000
  示例：1711500000123  （= 2026-03-27 02:00:00.123 UTC）

  CSV/JSON 内部列名统一为 "timestamp_ms"
  禁止使用：秒级浮点（精度丢失）、相对时间（无法跨模态对齐）

【文件命名规范】
  单文件：{robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}.{ext}
  目录   ：session_{robot_id}_{session_id}/
  元数据 ：session_{robot_id}_{session_id}/meta.json

  robot_id  : 机器人 ID，小写字母+数字，最长 16 字符，如 bot01 / amr_007
  session_id: 会话 ID，格式 YYYYMMDDTHHMMSS，如 20260327T103000（UTC 时间）
  modality  : 数据类型简称（见 MODALITY_NAMES）
  index     : 该模态下的文件序号，6 位补零
  start_ms  : 文件内数据的起始时间戳（ms）
"""
from __future__ import annotations
import re
from datetime import datetime, timezone
from enum import Enum


# ─────────────────────────────────────────────────────────────────
# 模态简称映射（DataType → 文件名中的 modality 字段）
# ─────────────────────────────────────────────────────────────────

MODALITY_NAMES: dict[str, str] = {
    "video":        "video",
    "point_cloud":  "lidar",
    "trajectory":   "traj",
    "pose":         "pose",
    "imu":          "imu",
    "depth":        "depth",
    "rgb_depth":    "rgbd",
    "audio":        "audio",
    "gps":          "gps",
    "force_torque": "ft",
    "lidar_scan":   "scan",
    "unknown":      "raw",
}

# ─────────────────────────────────────────────────────────────────
# 时间戳规范常量
# ─────────────────────────────────────────────────────────────────

TIMESTAMP_COLUMN = "timestamp_ms"          # CSV/JSON 内部统一列名
TIMESTAMP_UNIT   = "milliseconds"          # 单位说明
TIMESTAMP_TZ     = "UTC"                   # 时区
TIMESTAMP_DIGITS = 13                      # 标准 ms 时间戳位数

# Unix ms 时间戳合法范围
# 下限：2000-01-01 00:00:00 UTC
# 上限：2100-01-01 00:00:00 UTC
TS_MIN_MS: int = 946_684_800_000
TS_MAX_MS: int = 4_102_444_800_000

# ─────────────────────────────────────────────────────────────────
# 文件命名规范
# ─────────────────────────────────────────────────────────────────

# robot_id：仅允许小写字母、数字、下划线，长度 1~16
ROBOT_ID_PATTERN = re.compile(r"^[a-z0-9_]{1,16}$")

# session_id：YYYYMMDDTHHMMSS（UTC）
SESSION_ID_PATTERN = re.compile(r"^\d{8}T\d{6}$")

# 完整文件名模式（不含扩展名）
# 示例：bot01_20260327T103000_lidar_000001_1711500000123
FILENAME_PATTERN = re.compile(
    r"^(?P<robot_id>[a-z0-9_]{1,16})"
    r"_(?P<session_id>\d{8}T\d{6})"
    r"_(?P<modality>[a-z_]+)"
    r"_(?P<index>\d{6})"
    r"_(?P<start_ms>\d{13})$"
)

# ─────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────

def now_ms() -> int:
    """当前 UTC 时间（毫秒）"""
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def ms_to_iso(ts_ms: int) -> str:
    """毫秒时间戳 → ISO 8601 字符串（UTC，含毫秒）
    示例：1711500000123 → '2026-03-27T02:00:00.123Z'
    """
    dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts_ms % 1000:03d}Z"


def ms_to_session_id(ts_ms: int) -> str:
    """毫秒时间戳 → session_id 格式
    示例：1711500000123 → '20260327T020000'
    """
    dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
    return dt.strftime("%Y%m%dT%H%M%S")


def session_id_to_ms(session_id: str) -> int:
    """session_id → 毫秒时间戳（该秒的 000ms）
    示例：'20260327T103000' → 1711533000000
    """
    dt = datetime.strptime(session_id, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def validate_robot_id(robot_id: str) -> tuple[bool, str]:
    """校验 robot_id 格式"""
    if not ROBOT_ID_PATTERN.match(robot_id):
        return False, f"robot_id '{robot_id}' 不合规：仅允许小写字母、数字、下划线，长度 1~16"
    return True, ""


def validate_timestamp_ms(ts_ms: int) -> tuple[bool, str]:
    """校验 ms 时间戳是否在合法范围内"""
    if not isinstance(ts_ms, (int, float)):
        return False, f"时间戳必须为数值类型，实际为 {type(ts_ms).__name__}"
    ts_ms = int(ts_ms)
    if not (TS_MIN_MS <= ts_ms <= TS_MAX_MS):
        return False, (f"时间戳 {ts_ms} 超出合法范围 "
                       f"[{TS_MIN_MS}, {TS_MAX_MS}]（2000-01-01 ~ 2100-01-01 UTC）")
    return True, ""


def make_filename(robot_id: str, session_id: str, modality: str,
                  index: int, start_ms: int, ext: str) -> str:
    """
    生成标准文件名（不含路径）

    示例：
        make_filename("bot01", "20260327T103000", "lidar", 1, 1711533000123, ".pcd")
        → "bot01_20260327T103000_lidar_000001_1711533000123.pcd"
    """
    ok, err = validate_robot_id(robot_id)
    if not ok:
        raise ValueError(err)
    ok, err = validate_timestamp_ms(start_ms)
    if not ok:
        raise ValueError(err)
    ext = ext if ext.startswith(".") else f".{ext}"
    return f"{robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}{ext}"


def parse_filename(filename: str) -> dict | None:
    """
    解析标准文件名，返回各字段字典；不匹配则返回 None

    示例：
        parse_filename("bot01_20260327T103000_lidar_000001_1711533000123.pcd")
        → {"robot_id": "bot01", "session_id": "20260327T103000",
           "modality": "lidar", "index": 1, "start_ms": 1711533000123, "ext": ".pcd"}
    """
    import os
    stem, ext = os.path.splitext(filename)
    m = FILENAME_PATTERN.match(stem)
    if not m:
        return None
    return {
        "robot_id":   m.group("robot_id"),
        "session_id": m.group("session_id"),
        "modality":   m.group("modality"),
        "index":      int(m.group("index")),
        "start_ms":   int(m.group("start_ms")),
        "ext":        ext,
    }


def make_session_dir(robot_id: str, session_id: str) -> str:
    """生成标准 Session 目录名"""
    return f"session_{robot_id}_{session_id}"
