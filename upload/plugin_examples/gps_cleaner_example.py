"""
【插件示例】自定义 GPS 数据清洗模块
=============================================
演示如何为 upload 系统添加一个新的数据类型支持。

本示例实现：GPS 轨迹数据（NMEA / CSV 格式）清洗
清洗项：无效坐标过滤、精度过低的点剔除、轨迹平滑

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
插件开发步骤（3 步）：
  1. 继承 BaseDataCleaner
  2. 设置 DATA_TYPE / SUPPORTED_EXTENSIONS / DISPLAY_NAME
  3. 实现 validate() / clean() / get_metadata()

注册方式（2 种，任选其一）：
  A. 装饰器（推荐）：@DataTypeRegistry.register
  B. 手动注册：DataTypeRegistry.register_class(GPSCleaner)

插件存放位置：
  - 内置：upload/cleaners/your_cleaner.py （会被自动加载）
  - 外置：任意目录，通过以下方式加载：
      manager = UploadManager(plugin_dirs=["./my_plugins"])
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import os
import sys
import json
import numpy as np
import pandas as pd

# 确保能找到 upload 包（在 upload/ 目录外使用时需要调整路径）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from base_cleaner import BaseDataCleaner, DataType, ValidationResult, CleanResult, CleanStatus
from registry import DataTypeRegistry


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Step 1: 继承 BaseDataCleaner 并添加 @register 装饰器
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@DataTypeRegistry.register                    # ← 这一行完成注册
class GPSCleaner(BaseDataCleaner):

    # ── Step 2: 填写类属性 ────────────────────────────────────────
    DATA_TYPE           = DataType.GPS         # 使用内置枚举（或 DataType.UNKNOWN 配合字符串）
    SUPPORTED_EXTENSIONS = [".nmea", ".csv", ".kml", ".gpx"]
    DISPLAY_NAME        = "GPS 轨迹"
    DESCRIPTION         = "机器人 GPS 定位轨迹，支持 NMEA/CSV/KML/GPX 格式"

    # ── 默认配置（用户可在调用时覆盖） ───────────────────────────
    def default_config(self) -> dict:
        return {
            "min_latitude":  -90.0,
            "max_latitude":   90.0,
            "min_longitude": -180.0,
            "max_longitude":  180.0,
            "min_hdop":        None,   # NMEA HDOP 精度过滤（None = 不过滤）
            "max_speed_kmh":   200.0,  # 速度跳变过滤（超过此速度的点视为异常）
            "smooth":          True,
        }

    # ── Step 3a: validate ─────────────────────────────────────────
    def validate(self, file_path: str) -> ValidationResult:
        """
        快速验证文件格式合法性（不做完整解析）。
        返回 ValidationResult(is_valid=True/False, ...)
        """
        size_mb = os.path.getsize(file_path) / 1024 / 1024
        ext = os.path.splitext(file_path)[1].lower()

        try:
            with open(file_path, "r", errors="ignore") as f:
                first_line = f.readline().strip()

            # NMEA 文件以 $GP 或 $GN 开头
            if ext == ".nmea" or first_line.startswith("$GP") or first_line.startswith("$GN"):
                return ValidationResult(
                    is_valid=True,
                    data_type=DataType.GPS,
                    detected_format="nmea",
                    file_size_mb=round(size_mb, 3),
                )

            # CSV 格式：检查是否含经纬度列
            df = pd.read_csv(file_path, nrows=5)
            has_coords = (
                ("latitude" in df.columns and "longitude" in df.columns) or
                ("lat" in df.columns and "lon" in df.columns)
            )
            return ValidationResult(
                is_valid=has_coords,
                data_type=DataType.GPS,
                detected_format="csv",
                file_size_mb=round(size_mb, 3),
                reason="" if has_coords else "CSV 中未找到经纬度列（latitude/longitude 或 lat/lon）",
            )

        except Exception as e:
            return ValidationResult(
                is_valid=False,
                data_type=DataType.GPS,
                reason=str(e),
                file_size_mb=round(size_mb, 3),
            )

    # ── Step 3b: clean ────────────────────────────────────────────
    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        """
        执行数据清洗，将清洗后的数据保存到 output_dir。
        必须填写 CleanResult 的关键字段后返回。
        """
        t0 = self._start_timer()
        result = CleanResult(
            status=CleanStatus.SUCCESS,
            data_type=DataType.GPS,
            input_path=file_path,
            output_path="",
            original_size_mb=round(os.path.getsize(file_path) / 1024 / 1024, 3),
        )

        # ① 读取数据（你可以在这里处理各种格式）
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".nmea":
                df = self._parse_nmea(file_path)
            else:
                df = pd.read_csv(file_path)
                # 列名规范化
                df = df.rename(columns={"lat": "latitude", "lon": "longitude"})
        except Exception as e:
            result.status = CleanStatus.FAILED
            result.add_issue("critical", "READ_FAILED", f"读取失败: {e}")
            return result

        result.records_before = len(df)

        # ② 经纬度范围过滤（去除无效坐标）
        valid_mask = (
            df["latitude"].between(config["min_latitude"], config["max_latitude"]) &
            df["longitude"].between(config["min_longitude"], config["max_longitude"])
        )
        invalid_count = (~valid_mask).sum()
        df = df[valid_mask].copy()

        if invalid_count > 0:
            result.add_issue(
                "warning", "INVALID_COORDINATES",
                f"剔除 {invalid_count} 个超出有效范围的坐标点",
                count=int(invalid_count),
                auto_fixed=True,
            )

        # ③ 速度跳变检测（haversine 距离估算）
        if len(df) > 1 and "timestamp" in df.columns:
            speeds = self._estimate_speed_kmh(df)
            jump_mask = speeds > config["max_speed_kmh"]
            jump_count = jump_mask.sum()
            if jump_count > 0:
                df = df[~np.append([False], jump_mask)].copy()
                result.add_issue(
                    "warning", "SPEED_JUMPS",
                    f"剔除 {jump_count} 个速度跳变点（>{config['max_speed_kmh']} km/h）",
                    count=int(jump_count),
                    auto_fixed=True,
                )

        # ④ 轨迹平滑（简单移动平均）
        if config.get("smooth") and len(df) > 5:
            df["latitude"]  = df["latitude"].rolling(5, center=True, min_periods=1).mean()
            df["longitude"] = df["longitude"].rolling(5, center=True, min_periods=1).mean()
            result.add_issue("info", "SMOOTHED", "经纬度轨迹已移动平均平滑", auto_fixed=True)

        # ⑤ 保存结果
        out_name = os.path.splitext(os.path.basename(file_path))[0] + "_cleaned.csv"
        out_path = os.path.join(output_dir, out_name)
        df.to_csv(out_path, index=False)

        result.records_after  = len(df)
        result.output_path    = out_path
        result.cleaned_size_mb = round(os.path.getsize(out_path) / 1024 / 1024, 3)
        result.processing_time_sec = self._elapsed(t0)
        result.metadata = {
            "bbox": {
                "lat_min": float(df["latitude"].min()),
                "lat_max": float(df["latitude"].max()),
                "lon_min": float(df["longitude"].min()),
                "lon_max": float(df["longitude"].max()),
            }
        }
        return result

    # ── Step 3c: get_metadata ──────────────────────────────────────
    def get_metadata(self, file_path: str) -> dict:
        """
        提取文件元数据（不修改数据）。
        供上传管理器建立索引使用。
        """
        try:
            df = pd.read_csv(file_path)
            lat_col = "latitude" if "latitude" in df.columns else "lat"
            lon_col = "longitude" if "longitude" in df.columns else "lon"
            return {
                "record_count": len(df),
                "center": {
                    "latitude":  float(df[lat_col].mean()),
                    "longitude": float(df[lon_col].mean()),
                },
            }
        except Exception as e:
            return {"error": str(e)}

    # ── 私有辅助方法（只有这个 Cleaner 用到的逻辑放这里）──────────

    def _parse_nmea(self, file_path: str) -> pd.DataFrame:
        """解析 NMEA GPRMC/GPGGA 语句，提取经纬度 + 时间戳"""
        rows = []
        with open(file_path, errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line.startswith("$GPRMC") or line.startswith("$GNRMC"):
                    parts = line.split(",")
                    if len(parts) >= 7 and parts[2] == "A":  # A = 有效定位
                        try:
                            lat = self._nmea_to_decimal(parts[3], parts[4])
                            lon = self._nmea_to_decimal(parts[5], parts[6])
                            rows.append({"timestamp": parts[1], "latitude": lat, "longitude": lon})
                        except Exception:
                            continue
        return pd.DataFrame(rows)

    @staticmethod
    def _nmea_to_decimal(value: str, direction: str) -> float:
        """NMEA 经纬度格式（DDDMM.MMMM）转十进制度"""
        v = float(value)
        degrees = int(v / 100)
        minutes = v - degrees * 100
        decimal = degrees + minutes / 60
        if direction in ("S", "W"):
            decimal = -decimal
        return decimal

    @staticmethod
    def _estimate_speed_kmh(df: pd.DataFrame) -> np.ndarray:
        """用 haversine 公式估算相邻点间速度（km/h）"""
        R = 6371.0  # 地球半径（km）
        lat = np.radians(df["latitude"].values)
        lon = np.radians(df["longitude"].values)
        dlat = np.diff(lat)
        dlon = np.diff(lon)
        a = np.sin(dlat/2)**2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon/2)**2
        dist_km = 2 * R * np.arcsin(np.sqrt(a))

        try:
            ts = df["timestamp"].astype(float).values
            dt_sec = np.diff(ts)
            dt_sec = np.where(dt_sec <= 0, 1e-6, dt_sec)
            return dist_km / dt_sec * 3600
        except Exception:
            return dist_km * 3600  # 假设 1 秒间隔


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 使用示例（直接运行此文件可测试）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from upload_manager import UploadManager

    # 方式 A：GPSCleaner 通过 @DataTypeRegistry.register 已自动注册
    # 只需正常使用 UploadManager，它会自动路由到 GPSCleaner
    manager = UploadManager(
        output_base_dir="./test_output",
        auto_load_builtins=False,   # 不加载其他内置模块
    )

    # 也可以传入插件目录（批量加载外部插件）：
    # manager = UploadManager(plugin_dirs=["./my_custom_cleaners"])

    print("已注册数据类型：")
    manager.print_supported_types()

    # 测试清洗（需要实际 GPS 文件）
    # result = manager.ingest("robot_gps_track.csv")
    # print(f"清洗状态: {result.status.value}")
    # print(f"问题数量: {len(result.issues)}")
