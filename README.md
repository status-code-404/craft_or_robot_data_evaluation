# 机器人数据质量评分系统

> 面向具身智能机器人的多模态数据**全流程处理工具链**：从数据上传规范，到脱敏预处理，再到质量评分报告，覆盖从采集到训练就绪的完整链路。

---

## 给 AI 助手 / 接手开发者

> 本节帮助其他模型或开发者快速了解项目背景，建议**优先阅读**。

**完整对话历史**（共 9 轮，记录每轮需求、实现决策、测试结论）：

```
docs/conversations.md
```

**项目记忆速查**（架构、关键决策、用户偏好）：

```
docs/MEMORY.md
```

**项目演进摘要**：

| 轮次 | 核心产出 |
|------|---------|
| 1–2 | 智能体框架设计、数据质量 Agent 原型 |
| 3–4 | 记忆系统、Phase 1 数据上传 + 插件化清洗架构 |
| 5 | `upload/standards.py`：统一命名规范 + 时间戳规范（UTC ms） |
| 6 | `upload/naming/`：validator / renamer / timestamp_aligner |
| 7 | `preprocess/`：脱敏（YOLO/Aliyun/URL）+ 时空对齐（frame_bundle/MCAP） |
| 8 | `scoring/`：6维评分 + 场景语义分析（Claude Vision/YOLO）+ HTML 报告 |
| 9 | 步态 HOG 降级、脱敏检查对比卡片、README 全面整理 |

**关键技术决策**（详见 conversations.md）：
- `upload/__init__.py` 有 bug（import 缺相对路径），所有模块通过 `sys.modules` 手动注入绕过
- mediapipe 仅支持 Python 3.9+，Python 3.8 自动降级 OpenCV HOG
- 脱敏后端优先级：`ultralytics YOLOv8 > OpenCV Haar+HOG`（scoring 模块内）
- HTML 报告完全自包含（无本地依赖，仅 Chart.js 从 CDN 加载）

---

## 验收测试结果

**测试数据**：`E:\homework\test_video\test1.mp4`、`test2.mp4`

**报告位置**：`E:\homework\test_video\reports\test1\`、`test2\`

| 维度 | test1.mp4 | test2.mp4 |
|------|-----------|-----------|
| **综合评分** | **85.4 / 100 [B 级]** | **98.4 / 100 [A 级]** |
| 清晰度 | 100.0 ✅ | 97.0 ✅ |
| 动作连贯度 | 98.9 ✅ | 99.8 ✅ |
| 步态评分 | 29.1 ⚠️ (HOG 降级) | — (未检测到人体) |
| 数据完整性 | — (纯视频) | — (纯视频) |
| 传感器质量 | — (无传感器数据) | — (无传感器数据) |
| 位姿质量 | — (无位姿数据) | — (无位姿数据) |
| 脱敏检查 | 含原图/打码对比展示 | 含原图/打码对比展示 |

> `—` 表示该维度无对应数据，自动跳过，不计入总分。

**重新生成报告**（任何时候可运行）：
```bash
python run_score.py test_video/test1.mp4 --output test_video/reports/test1 --session-id test1 --open
python run_score.py test_video/test2.mp4 --output test_video/reports/test2 --session-id test2 --open
```

---

## 项目概览

本项目由三个模块组成，串联完成机器人数据从"原始采集"到"训练可用"的全流程：

```
采集数据
   │
   ▼
[模块 1] upload/ ── 命名规范 + 时间戳对齐
   │    确保多模态文件按统一格式命名，跨传感器时间戳可对齐
   │
   ▼
[模块 2] preprocess/ ── 脱敏 + 时空打包
   │    自动遮挡人脸/车牌，可选将多模态数据合并为对齐数据包
   │
   ▼
[模块 3] scoring/ ── 质量评分 + HTML 报告
        对数据的清晰度、连贯性、完整性等6个维度打分，输出可视化报告
```

---

## 一键上手

### 安装依赖

```bash
pip install opencv-python-headless numpy PyYAML
```

### 对视频打分并查看报告

```bash
# 单个视频
python run_score.py 你的视频.mp4 --open

# 多个视频（不同视角，合并为一个 Session 评分）
python run_score.py cam0.mp4 cam1.mp4 cam2.mp4 --open

# 指定输出目录
python run_score.py test1.mp4 --output ./reports --open
```

`--open` 参数会在打分完成后自动在浏览器打开 HTML 报告。

---

## 三个模块详解

### 模块 1：upload/ — 数据规范层

**解决的问题**：多台机器人、多种传感器采集的数据命名混乱，时间戳格式不统一，无法跨模态对齐。

**核心规范**：

```
文件命名格式：
{robot_id}_{session_id}_{modality}_{index:06d}_{start_ms}.{ext}

示例：
bot01_20260327T103000_lidar_000001_1711533000123.pcd
bot01_20260327T103000_video_000000_1711533000000.mp4
bot01_20260327T103000_imu_000000_1711533000000.csv

时间戳：UTC 毫秒级 Unix 时间戳（13位整数）
```

**提供的工具**：

| 工具 | 用途 | 输出 |
|------|------|------|
| `upload/standards.py` | 解析/生成标准文件名，时间戳转换 | `parse_filename()` dict、`ms_to_iso()` |
| `upload/naming/validator.py` | 检查文件是否命名合规 | `FileValidationResult`（is_valid/errors/warnings）|
| `upload/naming/renamer.py` | 批量将不规范文件改名为标准格式 | `RenameCandidate[]`，支持 dry_run 预览 |
| `upload/naming/timestamp_aligner.py` | 多模态文件按时间戳对齐分组 | `AlignedGroup[]`（每组含各模态对应文件）、CSV 对齐清单 |

```python
# 示例：检查命名 + 对齐
from upload.naming.validator import validate_session_dir
from upload.naming.timestamp_aligner import TimestampAligner

report = validate_session_dir("./session_dir")
print(report.summary())  # 打印合规情况

aligner = TimestampAligner()
aligner.load_session("./session_dir")
groups = aligner.align(tolerance_ms=100)   # 100ms 容差
aligner.export_csv(groups, "aligned.csv")  # 导出对齐清单
```

---

### 模块 2：preprocess/ — 预处理层

**解决的问题**：原始采集数据含有人脸、车牌等敏感信息，不符合数据合规要求；多模态数据分散在各自文件，难以按帧使用。

**提供两项能力**：

#### ① 脱敏（必选）

自动检测并遮挡图片/视频中的人脸、人体等敏感信息。

| 后端 | 说明 | 适用场景 |
|------|------|---------|
| `local_model`（默认） | YOLOv8 本地运行，首次自动下载模型（~6MB） | 无网络/高隐私要求 |
| `url_api` | 调用自定义 REST API | 内部部署的检测服务 |
| `aliyun` | 阿里云 facebody API | 高精度人脸检测 |

**输出**：打码后的图片/视频帧 + `mask_*.png`（二值掩码）+ `detections_*.json`（检测结果）

#### ② 时空对齐（可选）

将同一时刻的多模态数据打包，方便后续训练按帧使用。

| 模式 | 输出 | 依赖 |
|------|------|------|
| `frame_bundle`（默认） | 每帧一个 zip 包 + `bundle_manifest.json` | 无 |
| `mcap` | 单个 `.mcap` 文件（ROS2 标准格式） | `pip install mcap` |

```bash
# 配置文件驱动
python -m preprocess.pipeline --session ./session_dir --output ./processed
```

配置示例（`preprocess_config.yaml`）：
```yaml
desensitize:
  backend: local_model   # local_model | url_api | aliyun
  method: gaussian       # gaussian | pixelate | solid_black

align:
  enabled: true
  mode: frame_bundle     # frame_bundle | mcap
```

---

### 模块 3：scoring/ — 质量评分层

**解决的问题**：数据采集完成后缺乏客观的质量评估，无法在训练前发现低质量数据（模糊帧、跳变帧、数据缺失等）。

**7 个评分维度**：

| 维度 | 权重 | 需要的数据 | 评估内容 |
|------|------|----------|---------|
| 数据完整性 | 25% | 所有文件 | 期望模态是否齐全，各时刻数据是否对齐 |
| 清晰度 | 20% | 视频/图片 | Laplacian 方差，逐帧检测模糊帧 |
| 动作连贯度 | 20% | 视频 | Farneback 光流，检测画面跳变/突变 |
| 传感器质量 | 15% | IMU/GPS CSV | 完整率 + 采样规律性 + IQR 异常值 |
| 位姿质量 | 10% | pose/traj 文件 | 四元数归一化 + 位置跳变率 |
| 步态评分 | 10% | 视频 | MediaPipe/HOG 行人检测 + FFT 周期性 |
| **脱敏检查** | 展示 | 视频/图片 | **检测人脸/人体，展示原图 vs 打码对比** |

> 脱敏检查不计入综合评分，仅在报告中展示效果。

**综合评分等级**：

| 等级 | 分数 | 含义 |
|------|------|------|
| **A** | ≥ 90 | 优秀，可直接用于训练 |
| **B** | 75–89 | 良好，轻微问题可接受 |
| **C** | 60–74 | 一般，建议检查问题帧 |
| **D** | 45–59 | 较差，部分数据需重采 |
| **F** | < 45 | 不合格，数据质量不满足训练需求 |

**HTML 报告内容**：

```
报告结构：
┌──────────────────────────────────────────────────────┐
│  标题 + Session/Robot 信息 + 生成时间                  │
├──────────────────────────────────────────────────────┤
│  综合评分卡：[99.0分] [A级] 数据时长/文件数/维度数       │
├───────────────────┬──────────────────────────────────┤
│  雷达图（Chart.js） │  各维度评分条（颜色区分好/警告/差） │
├──────────────────────────────────────────────────────┤
│  场景概览：场景类型/活动/光照/关键物体                   │
├──────────────────────────────────────────────────────┤
│  数据模态分布表                                         │
├──────────────────────────────────────────────────────┤
│  [可折叠] 清晰度 — 帧级评分折线图 + 最清晰/最模糊帧缩略图 │
│  [可折叠] 动作连贯度 — 光流评分曲线 + 跳变帧标注         │
│  [可折叠] 步态评分 — 检测率/周期性详情                   │
│  [可折叠] 脱敏检查 — 原图 vs 打码对比（每帧并排展示）     │
├──────────────────────────────────────────────────────┤
│  综合建议列表                                           │
└──────────────────────────────────────────────────────┘
```

报告为**单个自包含 HTML 文件**（无外部依赖），双击即可在浏览器中查看。

---

## 可选依赖汇总

```bash
# 必选（清晰度 + 连贯度 + 脱敏检查）
pip install opencv-python-headless numpy PyYAML

# 传感器质量评分
pip install pandas

# 步态评分（精确版）
pip install mediapipe   # Python 3.9+；3.8 自动降级 OpenCV HOG

# 场景语义分析（Claude Vision 模式）
pip install anthropic

# 脱敏检测精度提升（YOLO 替代 Haar 级联）
pip install ultralytics

# MCAP 格式输出（preprocess 模块）
pip install mcap
```

---

## 常用命令速查

```bash
# 打分（自动在浏览器打开报告）
python run_score.py 视频.mp4 --open

# 多视角视频
python run_score.py cam0.mp4 cam1.mp4 --output ./reports --open

# Session 目录（含多模态）
python run_score.py --session ./session_dir --output ./reports

# 预处理脱敏
python -m preprocess.pipeline --session ./session_dir --output ./processed

# 命名校验
python -c "from upload.naming.validator import validate_session_dir; print(validate_session_dir('./session_dir').summary())"

# 启用 Claude 场景分析
set ANTHROPIC_API_KEY=sk-ant-...
python run_score.py 视频.mp4 --open
```

---

## 常见问题

**Q: 只有视频，其他维度为什么显示"跳过"？**
正常。传感器/位姿维度需要对应文件，跳过的维度不参与总分，权重自动归一化。

**Q: 多个视角的视频如何合并为一个 Session 评分？**
直接把多个视频路径都传给 `run_score.py`，它们会被视为同一 Session 的不同文件。

**Q: 脱敏检查和 preprocess 脱敏有什么区别？**
- **scoring 脱敏检查**：对采样帧做检测，在报告里展示原图/打码对比，帮你判断"是否需要脱敏"
- **preprocess 脱敏**：对完整视频/图片批量处理，输出真正的匿名化文件

**Q: 步态评分为什么很低？**
HOG 降级模式（Python 3.8 + 无 mediapipe）对视角和遮挡更敏感。安装 Python 3.9 后可用完整 MediaPipe。

**Q: 如何自定义评分权重？**
修改 `scoring/scoring_config.yaml` 中的 `weights` 字段，然后 `--config scoring/scoring_config.yaml`。
