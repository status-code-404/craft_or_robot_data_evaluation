# 数据清洗插件开发指南

## 概览

`upload` 模块采用**插件化架构**，内置支持 6 种机器人数据类型，
同时允许用户通过继承 `BaseDataCleaner` 快速扩展新类型。

---

## 内置数据类型一览

| 数据类型 | `DataType` 枚举 | 支持扩展名 | 清洗模块 |
|---------|---------------|----------|--------|
| RGB 视频 | `VIDEO` | `.mp4 .avi .mkv .mov .h264` | `cleaners/video.py` |
| 激光雷达点云 | `POINT_CLOUD` | `.pcd .ply .las .bin .xyz` | `cleaners/point_cloud.py` |
| 运动轨迹 | `TRAJECTORY` | `.txt .csv .json .tum .kitti` | `cleaners/trajectory.py` |
| 6DOF 位姿 | `POSE` | `.csv .json .txt .pose` | `cleaners/pose.py` |
| IMU 惯性测量 | `IMU` | `.csv .json .bin .imu` | `cleaners/imu.py` |
| 深度图 | `DEPTH` | `.png .tiff .npy .exr` | `cleaners/depth.py` |

> **注意**：同一扩展名（如 `.csv`）可能对应多个 Cleaner（轨迹、位姿、IMU、力矩）。
> 系统会依次调用 `validate()` 确认匹配后才执行 `clean()`。

---

## 每个内置模块的清洗说明

### 📹 视频（`VideoCleaner`）

| 清洗项 | 方法 | 默认行为 |
|-------|------|---------|
| 黑帧剔除 | 帧均值阈值 | 均值 < 8 的帧剔除 |
| 模糊帧统计 | 拉普拉斯方差 | 记录但不剔除（运动模糊可能正常）|
| 帧率检测 | OpenCV | 记录在 metadata 中 |

**配置项**：
```python
{
    "black_frame_threshold": 8,     # 黑帧均值阈值
    "blur_threshold": 50.0,         # 模糊判断阈值（拉普拉斯方差）
    "remove_black_frames": True,    # 是否剔除黑帧
}
```

---

### ☁️ 点云（`PointCloudCleaner`）

| 清洗项 | 方法 | 默认行为 |
|-------|------|---------|
| NaN/Inf 去除 | `np.isfinite()` | 自动剔除 |
| 距离范围过滤 | 欧氏距离 | 保留 0.1m ~ 200m |
| 离群点过滤 | KNN 统计方法 | k=20, std_ratio=2.0 |
| 体素降采样 | 格网哈希 | voxel_size=0.05m |

**配置项**：
```python
{
    "remove_outliers": True,
    "outlier_k": 20,
    "outlier_std_ratio": 2.0,
    "voxel_size": 0.05,        # 0 = 不降采样
    "max_range_m": 200.0,
    "min_range_m": 0.1,
}
```

---

### 🛤️ 轨迹（`TrajectoryCleaner`）

| 清洗项 | 方法 | 默认行为 |
|-------|------|---------|
| 重复时间戳去除 | pandas `drop_duplicates` | 自动去除 |
| 缺失值插值 | 线性插值 | 自动修复 |
| 跳变检测 | 帧间欧氏距离 | 阈值 1.0m/帧，记录 warning |
| 轨迹平滑 | Savitzky-Golay | 窗口=11，3 阶多项式 |

支持格式自动识别：`TUM` / `KITTI` / `CSV` / `JSON`

---

### 🤖 位姿（`PoseCleaner`）

| 清洗项 | 方法 | 默认行为 |
|-------|------|---------|
| 四元数归一化 | 向量归一化 | 模偏离 1.0 超过 0.01 时修正 |
| 欧拉角转换 | 标准公式 | 自动转为四元数存储 |
| 位置跳变修复 | 线性插值 | 阈值 1.0m，自动插值 |

---

### 📡 IMU（`IMUCleaner`）

| 清洗项 | 方法 | 默认行为 |
|-------|------|---------|
| 毛刺检测 | 5σ 阈值 | 剔除并线性插值 |
| 零偏去除 | 前 0.5s 静止数据均值 | 自动估算并去除 |
| 重力检查 | 加速度计模长 | 偏离 9.81±0.5 时警告 |
| 低通滤波 | Butterworth 4 阶 | 截止频率 30Hz |

---

### 🗺️ 深度图（`DepthCleaner`）

| 清洗项 | 方法 | 默认行为 |
|-------|------|---------|
| 无效像素标记 | 值为 0 或超出范围 | 统计占比 |
| 孔洞填充 | OpenCV inpainting | TELEA 算法 |
| 深度范围截断 | numpy clip | 保留 0.1m ~ 10m |

---

## 开发自定义插件（3 步）

### 步骤 1：创建插件文件

```python
# my_plugins/lidar_intensity_cleaner.py
import sys
sys.path.insert(0, "/path/to/upload")

from base_cleaner import BaseDataCleaner, DataType, ValidationResult, CleanResult, CleanStatus
from registry import DataTypeRegistry
```

### 步骤 2：继承并实现

```python
@DataTypeRegistry.register
class LidarIntensityCleaner(BaseDataCleaner):

    # ① 必填类属性
    DATA_TYPE            = DataType.POINT_CLOUD   # 复用已有类型，或 DataType.UNKNOWN
    SUPPORTED_EXTENSIONS = [".bin_intensity"]      # 自定义扩展名
    DISPLAY_NAME         = "激光雷达强度点云"
    DESCRIPTION          = "含强度通道的 Velodyne 点云"

    # ② 默认配置（用户可覆盖）
    def default_config(self) -> dict:
        return {
            "min_intensity": 0,
            "max_intensity": 255,
        }

    # ③ 验证（快速，不做完整解析）
    def validate(self, file_path: str) -> ValidationResult:
        size_mb = os.path.getsize(file_path) / 1024 / 1024
        fsize = os.path.getsize(file_path)
        # Velodyne 带强度：每点 4 个 float32 = 16 字节
        is_valid = fsize % 16 == 0 and fsize > 0
        return ValidationResult(
            is_valid=is_valid,
            data_type=DataType.POINT_CLOUD,
            detected_format="velodyne_intensity",
            file_size_mb=round(size_mb, 3),
        )

    # ④ 清洗主逻辑
    def clean(self, file_path: str, output_dir: str, config: dict) -> CleanResult:
        t0 = self._start_timer()
        result = CleanResult(
            status=CleanStatus.SUCCESS,
            data_type=DataType.POINT_CLOUD,
            input_path=file_path,
            output_path="",
            original_size_mb=round(os.path.getsize(file_path) / 1024 / 1024, 3),
        )

        # 读取 (x, y, z, intensity)
        points = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
        result.records_before = len(points)

        # 强度范围过滤
        mask = (points[:, 3] >= config["min_intensity"]) & \
               (points[:, 3] <= config["max_intensity"])
        removed = (~mask).sum()
        points = points[mask]

        if removed > 0:
            result.add_issue("info", "INTENSITY_FILTERED",
                             f"过滤 {removed} 个强度超出范围的点",
                             count=int(removed), auto_fixed=True)

        # 保存
        out_path = os.path.join(output_dir, "cleaned.bin")
        points.tofile(out_path)

        result.records_after = len(points)
        result.output_path = out_path
        result.cleaned_size_mb = round(os.path.getsize(out_path) / 1024 / 1024, 3)
        result.processing_time_sec = self._elapsed(t0)
        result.metadata = {"intensity_range": [float(points[:, 3].min()), float(points[:, 3].max())]}
        return result

    # ⑤ 元数据提取
    def get_metadata(self, file_path: str) -> dict:
        pts = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
        return {"point_count": len(pts), "has_intensity": True}
```

### 步骤 3：加载插件

```python
from upload_manager import UploadManager

# 方式 A：放入 upload/cleaners/ 目录（随系统自动加载）
manager = UploadManager()

# 方式 B：指定外部插件目录
manager = UploadManager(plugin_dirs=["./my_plugins"])

# 方式 C：代码中手动注册
from registry import DataTypeRegistry
DataTypeRegistry.register_class(LidarIntensityCleaner)
```

---

## 使用方式

### 基本用法

```python
from upload_manager import UploadManager

manager = UploadManager(output_base_dir="./cleaned_data")

# 单文件上传（自动识别类型）
result = manager.ingest("/data/robot_scan.pcd")
print(result.status.value)          # "success"
print(result.records_before)        # 清洗前点数
print(result.records_after)         # 清洗后点数
for issue in result.issues:
    print(f"[{issue.severity}] {issue.code}: {issue.description}")

# 手动指定类型（跳过自动识别）
from base_cleaner import DataType
result = manager.ingest("/data/imu_data.csv", data_type_hint=DataType.IMU)

# 覆盖默认配置
result = manager.ingest("/data/scan.pcd", clean_config={"voxel_size": 0.1})

# 批量上传
results = manager.ingest_batch([
    "/data/video.mp4",
    "/data/scan.pcd",
    "/data/trajectory.tum",
])
```

### 查看已支持类型

```python
manager.print_supported_types()
# 输出：
# 支持的数据类型：
# 数据类型         显示名称         支持扩展名
# ────────────────────────────────────────────────────────────
# video           RGB 视频         .mp4, .avi, .mkv, .mov, .h264
# point_cloud     激光雷达点云      .pcd, .ply, .las, .bin, .xyz
# trajectory      运动轨迹         .txt, .csv, .json, .tum, .kitti
# pose            6DOF 位姿        .csv, .json, .txt, .pose
# imu             IMU 惯性测量单元  .csv, .json, .bin, .imu
# depth           深度图           .png, .tiff, .npy, .exr
# gps             GPS 轨迹        .nmea, .csv, .kml, .gpx
```

---

## 时间戳与命名规范

所有 CSV/JSON 输出统一使用 `timestamp_ms` 列（UTC 毫秒级 int64）。内置 Cleaner 会在清洗结束后自动识别并转换时间戳格式。

### 支持的输入时间戳格式

| 格式 | 示例 | 自动识别规则 |
|------|------|-------------|
| `unix_ms` | `1711500000123` | 13位整数 |
| `unix_s` | `1711500000` | 10位整数 |
| `unix_s_float` | `1711500000.123` | ~10位浮点 |
| `unix_ns` | `1711500000123456789` | 19位整数 |
| `unix_us` | `1711500000123456` | 16位整数 |
| `ros_time` | `"1711500000 123456789"` | 两段整数字符串 |
| `iso8601` | `"2026-03-27T10:30:00.123Z"` | 字符串匹配 |
| `relative_s` | `0.033, 1.066, ...` | 小浮点（需会话基准） |
| `relative_ms` | `33, 1066, ...` | 小整数（需会话基准） |

相对时间格式在单独 `clean()` 调用时不作转换（无基准），需通过 `SessionPackage` 打包时提供 `base_ms`。

### 文件命名规范（会话打包后）

```
{robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}.{ext}
示例：bot01_20260327T103000_lidar_000001_1711533000123.pcd
```

### 会话打包示例

```python
from upload import SessionPackage, DataType

pkg = SessionPackage(robot_id="bot01", output_base="./sessions")
pkg.add("video.mp4",    DataType.VIDEO)
pkg.add("scan.xyz",     DataType.POINT_CLOUD)
pkg.add("imu_data.csv", DataType.IMU,  base_ms=pkg.session_ms)  # 相对时间戳需要 base_ms
pkg.add("traj.tum",     DataType.TRAJECTORY)
meta = pkg.build()
print(meta.to_json())
# 输出目录：session_bot01_20260327T103000/
# ├── meta.json
# ├── video/bot01_20260327T103000_video_000001_...mp4
# ├── lidar/bot01_20260327T103000_lidar_000001_...xyz
# ├── imu/bot01_20260327T103000_imu_000001_...csv  ← 内部时间戳已归一化
# └── traj/bot01_20260327T103000_traj_000001_...csv
```

---

## CleanResult 字段参考

| 字段 | 类型 | 说明 |
|------|------|------|
| `status` | `CleanStatus` | `success` / `partial` / `failed` / `skipped` |
| `data_type` | `DataType` | 识别的数据类型 |
| `input_path` | `str` | 原始文件路径 |
| `output_path` | `str` | 清洗后文件路径 |
| `original_size_mb` | `float` | 原始文件大小 |
| `cleaned_size_mb` | `float` | 清洗后文件大小 |
| `records_before` | `int` | 清洗前记录数（帧/点/行）|
| `records_after` | `int` | 清洗后记录数 |
| `processing_time_sec` | `float` | 处理耗时 |
| `issues` | `list[CleanIssue]` | 问题列表 |
| `metadata` | `dict` | 数据类型特有元数据 |

### CleanIssue 字段

| 字段 | 说明 |
|------|------|
| `severity` | `"critical"` / `"warning"` / `"info"` |
| `code` | 机器可读代码，如 `"NAN_POINTS_REMOVED"` |
| `description` | 人类可读描述 |
| `count` | 问题出现次数 |
| `auto_fixed` | 是否已自动修复 |
