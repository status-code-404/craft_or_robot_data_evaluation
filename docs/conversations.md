# 对话记录

---

## 第 1 轮 - 2026-03-27

**用户**：如何构建一个智能体，你清楚么

**Assistant 回答要点**：
- 介绍了 Agent 的基本组成：LLM + 工具 + 记忆 + 循环（ReAct）
- 触发了 claude-api skill，展示了三种构建方式：
  1. Claude API + Tool Runner（`@beta_tool` 装饰器）
  2. 手动 agentic loop（while True 循环）
  3. Claude Agent SDK（`query()` 函数）
- 提供了选择决策表

---

## 第 2 轮 - 2026-03-27

**用户需求**：构建"数据质量评估 Agent"
- 输入：机器人采集的视频 + 传感器数据
- 输出：严格 JSON 格式的质量报告
- 报告内容：
  - 清晰度评分
  - 动作连贯性评分
  - 敏感信息检测（人脸、人声、步态）

**Assistant 实现方案**：

### 架构选择
- 使用 Claude API + beta_tool（自动工具调用循环）
- Claude claude-opus-4-6 + adaptive thinking 作为推理核心

### 文件结构
```
E:\homework\data_quality_agent\
├── main.py              # Agent 主入口，CLI 工具
├── schema.py            # Pydantic 数据模型（QualityReport）
├── requirements.txt
└── tools/
    ├── video_clarity.py     # 清晰度（拉普拉斯方差）+ 连贯性（光流）
    ├── face_detector.py     # 人脸检测（DNN SSD + Haar Cascade fallback）
    ├── voice_detector.py    # 人声检测（silero-vad + webrtcvad fallback）
    ├── gait_detector.py     # 步态检测（MediaPipe Pose + FFT周期性分析）
    └── sensor_analyzer.py  # 传感器数据（完整性/缺口/异常值）
```

### 关键技术决策
| 功能 | 技术方案 | 备注 |
|------|---------|------|
| 清晰度 | 拉普拉斯方差 | 方差越大越清晰 |
| 连贯性 | Farneback 光流 | 检测帧间运动突变 |
| 人脸 | OpenCV DNN (SSD ResNet) | Haar Cascade fallback |
| 人声 | silero-vad | webrtcvad fallback，ffmpeg提取音频 |
| 步态 | MediaPipe Pose + FFT | 实验性，误报率高 |
| 传感器 | IQR异常检测 + 时序缺口检测 | pandas处理 |

### JSON报告 Schema（QualityReport）
- report_id, timestamp, data_source
- video_quality: clarity_score, motion_continuity_score, resolution, fps...
- sensor_quality: completeness_score, anomaly_count, data_gaps...
- sensitive_info: human_face, human_voice, human_gait（每个含 detected/confidence/timestamps）
- overall_quality_score（加权：视频30%+连贯30%+传感器20%+敏感信息20%）
- pass_quality_check, issues, recommendations, agent_reasoning_summary

### 使用方法
```bash
python main.py --video /path/to/video.mp4 --sensor /path/to/sensor.csv
```

---

## 第 3 轮 - 2026-03-27

**用户**：要求将每轮对话都写入记忆文件（本文件）
- 记录位置：C:\Users\manny.wang\.claude\projects\E--homework\memory\conversations.md
- MEMORY.md 为索引，conversations.md 为详细记录

---

## 第 4 轮 - 2026-03-27

**用户**：拆解 Phase 1（数据上传 + 清洗），要求：
- 支持多种机器人数据类型（点云、视频、轨迹、位姿等）
- 模块化、插件化架构
- 用户可自定义插入新数据类型模块
- 对每个模块给出示例文档

**Assistant 实现方案**：

### 文件结构
```
E:\homework\upload\
├── __init__.py
├── base_cleaner.py        # 抽象基类 + 数据模型（DataType, CleanResult, CleanIssue）
├── registry.py            # 单例注册表（@DataTypeRegistry.register 装饰器）
├── upload_manager.py      # 上传管理器（类型识别 + 路由 + 历史记录）
├── PLUGIN_GUIDE.md        # 插件开发文档
├── cleaners/              # 内置 Cleaner 模块（自动加载）
│   ├── video.py           # 视频：黑帧、模糊帧检测
│   ├── point_cloud.py     # 点云：NaN去除、离群点、体素降采样
│   ├── trajectory.py      # 轨迹：TUM/KITTI/CSV，跳变+平滑
│   ├── pose.py            # 位姿：四元数归一化，欧拉角转换
│   ├── imu.py             # IMU：零偏、毛刺、低通滤波
│   └── depth.py           # 深度图：孔洞修复、inpainting
└── plugin_examples/       # 插件开发示例
    ├── gps_cleaner_example.py        # GPS（NMEA/CSV），完整示例
    └── force_torque_example.py      # 力矩传感器，简化模板

```

### 架构核心
- **插件注册**：`@DataTypeRegistry.register` 装饰器自动注册
- **类型识别**：扩展名 → 候选列表 → 逐个 validate() 确认
- **3 步开发**：继承 → 设类属性 → 实现 validate/clean/get_metadata
- **3 种加载**：内置自动 / 外部目录 / 代码手动注册

### 支持数据类型（内置）
video, point_cloud, trajectory, pose, imu, depth
（GPS 和 force_torque 在 plugin_examples 中作为示例）

### CleanResult 关键字段
status, records_before/after, issues(severity/code/auto_fixed), metadata

---

## 第 5 轮 - 2026-03-27

**用户**：多个数据输入时，命名、时间戳要有统一规范，毫秒格式要给出规范

**Assistant 实现方案**：

### 新增文件
1. `E:\homework\upload\standards.py` — 统一命名与时间戳规范
2. `E:\homework\upload\normalizer.py` — 时间戳自动识别与转换引擎
3. `E:\homework\upload\session.py` — 多模态数据会话打包器

### 时间戳规范（standards.py）
- 统一格式：**UTC 毫秒级 Unix 时间戳（int64，13位）**
- 列名：`timestamp_ms`
- 合法范围：2000-01-01 ~ 2100-01-01 UTC
- `make_filename(robot_id, session_id, modality, index, start_ms, ext)`
- `validate_robot_id/timestamp_ms()`, `ms_to_iso()`, `ms_to_session_id()`

### 文件命名规范
```
{robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}.{ext}
示例：bot01_20260327T103000_lidar_000001_1711533000123.pcd
```

### 时间戳自动识别（normalizer.py）
支持 9 种格式：unix_ms / unix_s / unix_s_float / unix_ns / unix_us / ros_time / iso8601 / relative_s / relative_ms
- `detect_format()` 单值识别（位数启发式 + 字符串模式）
- `detect_column_format()` 列级投票（10个样本）
- `TimestampNormalizer.normalize_column()` 向量化转换
- `find_common_time_range()` / `clip_to_common_range()` 多模态对齐

### 会话打包（session.py）
```python
pkg = SessionPackage(robot_id="bot01", output_base="./sessions")
pkg.add("video.mp4", DataType.VIDEO)
pkg.add("imu.csv", DataType.IMU, base_ms=pkg.session_ms)
meta = pkg.build()
```
输出目录结构：`session_{robot_id}_{session_id}/` 含 meta.json + 各模态子目录

---

## 第 6 轮 - 2026-03-27

**用户需求**：单帧文件（video、点云、轨迹、位姿）接入时要有命名规范，保证跨模态时间戳一致

**背景**：standards.py 已有命名格式，本轮在 upload/naming/ 子包中补充三个模块

### 新增文件
```
E:\homework\upload\naming\
├── __init__.py              # 子包入口，导出三个模块公开 API
├── validator.py             # 命名合规校验
├── renamer.py               # 批量重命名（非合规 → 合规）
└── timestamp_aligner.py     # 多模态时间戳对齐
```

### validator.py
- `validate_file(path)` → FileValidationResult（is_valid, errors, warnings, parsed）
- `validate_session_dir(dir, extensions, recursive)` → SessionValidationReport（summary()、invalid_results）
- MODALITY_EXTENSIONS：各模态允许的扩展名白名单（仅产生 warning，不强制）

### renamer.py
- `batch_rename(dir, robot_id, session_id, modality, strategy, dry_run)` → list[RenameCandidate]
- RenameStrategy：EXTRACT_OR_MTIME / EXTRACT_ONLY / MTIME / SEQUENTIAL
- 时间戳推断：支持 13位ms、10位s、19位ns（ROS2）、小数秒格式自动提取
- `rename_summary(candidates)` 打印预览

### timestamp_aligner.py
- `TimestampAligner.load_session(dir)` 扫描所有合规文件
- `.align(tolerance_ms, reference_modality)` → list[AlignedGroup]（最近邻 bisect 算法）
- `.alignment_report(groups)` 文字报告（命中率、偏差统计）
- `.export_csv(groups, path)` 导出对齐清单 CSV
- `.filter_complete()` / `.filter_by_modality()` 过滤工具

### 测试结论
- 合规/不合规文件名校验 OK
- 时间戳提取（ms/s/ns/小数秒）全部 OK
- 3 模态（lidar/video/imu）50ms 容差对齐，帧偏差 ≤15ms，全组 complete=True

---

## 第 7 轮 - 2026-03-27

**用户需求**：构建数据预处理流水线（脱敏 + 时空对齐），通过配置驱动

**关键决策**：
- 脱敏后端：默认本地模型（ultralytics YOLO，支持云端自动下载权重），配置切换
- 时空对齐：根据配置判断是否合入 MCAP（mode: frame_bundle | mcap）

### 新增文件
```
E:\homework\preprocess\
├── __init__.py
├── config.py                    # 全部配置 dataclass + YAML 加载 + ${ENV} 展开
├── pipeline.py                  # Pipeline 主入口（CLI + Python API）
├── preprocess_config.yaml       # 配置模板（含注释）
├── requirements_preprocess.txt
├── desensitize\
│   ├── base.py                  # Detection, DesensitizeBackend (ABC)
│   ├── mask.py                  # ImageMask / PointCloudMask / MaskSaver
│   ├── backends\
│   │   ├── __init__.py          # build_backend() 工厂函数
│   │   ├── local_model.py       # YOLOv8（ultralytics）+ OpenCV DNN fallback
│   │   ├── url_api.py           # 通用 REST API（base64 图片，xyxy/coco bbox）
│   │   └── aliyun.py            # 阿里云 facebody20191230 SDK
│   └── processors\
│       ├── image.py             # ImageDesensitizer（process/process_dir）
│       └── pointcloud.py        # PointCloudDesensitizer（stub，预留投影法接口）
└── align\
    ├── frame_bundle.py          # FrameBundler → zip 或 directory
    └── mcap_writer.py           # McapAlignWriter → .mcap（仅 mode=mcap 时触发）
```

### 配置关键项
- `desensitize.backend`: local_model（默认）| url_api | aliyun
- `desensitize.local_model.model_path`: 空=自动下载，非空=直接加载
- `align.enabled`: false（默认），true 启用对齐
- `align.mode`: frame_bundle（默认）| mcap（需 pip install mcap）

### 本地模型自动下载逻辑
1. model_path 非空 → 直接加载
2. model_path 空 + model_url 非空 → 下载到 ~/.cache/preprocess/models/
3. 两者均空 → ultralytics.YOLO("yolov8n.pt") 自动下载（国内需代理）
4. ultralytics 未安装 → fallback OpenCV DNN（下载 yolov3.weights）

### 测试结论
- config 模块 OK（无第三方依赖）
- Detection/ImageMask/PointCloudMask 数据模型 OK
- build_backend() 工厂函数 OK
- frame_bundle 端到端（2模态×2帧 → 2个zip）OK

---

## 第 8 轮 - 2026-03-27（续）

**用户需求**：scoring 模块验收 + 最终输入支持多视角视频/图片列表

**完成内容**：
1. 补全 scoring/__init__.py / scoring/metrics/__init__.py / scoring/scoring_config.yaml
2. 新建 run_score.py（一键验收脚本）
   - 支持多个视频/图片文件（不同视角）: python run_score.py cam0.mp4 cam1.mp4
   - 支持文件列表: --filelist my_files.txt
   - 支持 Session 目录: --session path/to/dir
   - --open 自动浏览器打开 HTML 报告

**测试通过**：
- 空 Session -> 全 skip, HTML 13KB
- 单合成视频 -> 综合 80.7 分 [B], HTML 55KB
- 双视角合成视频 -> 综合 100 分 [A], HTML 49KB

**完整项目结构已实现**：upload/ + preprocess/ + scoring/ + run_score.py

---

## 第 9 轮 - 2026-03-27

**用户需求**：两视频单独评分；步态装库；报告加脱敏展示；README 三模块详解

**关键实现**：
- `gait.py` 双后端：MediaPipe → 失败降级 OpenCV HOG + FFT 周期性（Python 3.8 mediapipe 不支持）
- 新增 `scoring/metrics/desensitize_check.py`：Haar+HOG/YOLO 检测人脸人体，base64存原图+打码图
- `report.py` 渲染原图/打码对比卡片（`_render_desensitize_panel`）
- `README.md` 全面重写：开头三模块流程图+项目优点，每模块"解决什么/提供什么/输出什么"，评分等级表

**验收结果**（test1.mp4/test2.mp4 单独）：
- test1：85.4分 [B]，清晰度100，连贯度98.9，步态29.1(HOG)，含脱敏对比展示
- test2：98.4分 [A]，清晰度97，连贯度99.8，含脱敏对比展示

**README 已引用 conversations.md**（写在开头，方便其他模型读取项目历史）
