"""
预处理流水线配置
================
通过 YAML 文件驱动脱敏 + 时空对齐的所有参数。

支持 ${ENV_VAR} 环境变量展开（适合在 CI/生产环境中注入密钥）。

使用示例：
    from preprocess.config import load_config, default_config, save_config

    # 从 YAML 文件加载
    cfg = load_config("preprocess_config.yaml")

    # 使用默认配置（本地模型 + 对齐关闭）
    cfg = default_config()

    # 修改后保存为模板
    save_config(cfg, "my_config.yaml")

    # 切换后端
    cfg.desensitize.backend = "aliyun"
    cfg.desensitize.aliyun.access_key_id = "..."

配置文件结构：
    preprocess:
      desensitize:
        enabled: true
        backend: local_model       # local_model | url_api | aliyun
        targets: [face, license_plate]
        local_model: ...
        url_api: ...
        aliyun: ...
        output: ...
      align:
        enabled: false
        mode: frame_bundle         # frame_bundle | mcap
        ...
"""
from __future__ import annotations

import os
import re
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from typing import Any

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


# ─────────────────────────────────────────────────────────────────
# 子配置 dataclass
# ─────────────────────────────────────────────────────────────────

@dataclass
class LocalModelConfig:
    """
    本地模型后端配置（默认后端）

    model_path 为空时自动从云端下载：
      - ultralytics 直接调用 ultralytics.YOLO("yolov8n.pt") 触发自动下载
      - 或通过 model_url 指定自定义权重下载地址
    权重缓存在 ~/.cache/preprocess/models/
    """
    model_type: str = "yolo"        # yolo | opencv_dnn
    model_path: str = ""            # 本地权重路径，空 = 自动下载
    model_url: str = ""             # 自定义下载 URL，空 = 用 ultralytics 默认
    device: str = "cpu"             # cpu | cuda | mps
    confidence: float = 0.5         # 检测置信度阈值
    iou_threshold: float = 0.45     # NMS IoU 阈值
    # OpenCV DNN fallback 专用（当 ultralytics 未安装时）
    opencv_weights_url: str = "https://pjreddie.com/media/files/yolov3.weights"
    opencv_config_url: str = "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg"


@dataclass
class UrlApiConfig:
    """
    通用 REST API 后端配置

    接口约定（POST JSON）：
      请求：{"image": "<base64>", "targets": ["face", "license_plate"]}
      响应：{"detections": [{"label": "face", "confidence": 0.9,
                              "bbox": [x1, y1, x2, y2]}, ...]}
    """
    url: str = "http://localhost:8000/detect"
    api_key: str = ""
    timeout_sec: int = 30
    max_retries: int = 2
    # 响应格式：xyxy（x1y1x2y2） | coco（xywh）
    bbox_format: str = "xyxy"


@dataclass
class AliyunConfig:
    """
    阿里云视觉智能 API 后端配置
    SDK：alibabacloud-facebody20191230

    access_key_id / secret 支持 ${ENV_VAR} 占位符，
    如 access_key_id: "${ALIYUN_AK_ID}"
    """
    access_key_id: str = "${ALIYUN_AK_ID}"
    access_key_secret: str = "${ALIYUN_AK_SECRET}"
    region: str = "cn-shanghai"
    endpoint: str = ""              # 留空自动推断
    # 检测类型：face | body | vehicle（facebody API 支持的类型）
    api_type: str = "face"


@dataclass
class OutputConfig:
    """脱敏输出格式配置"""
    mask_format: str = "png"               # png（二值 mask 图）| json（bbox 列表文件）
    anonymize_method: str = "pixelate"     # pixelate | gaussian | solid_black
    pixelate_block_size: int = 16          # 像素化块大小（仅 pixelate）
    gaussian_blur_radius: int = 25         # 高斯核半径（仅 gaussian，必须为奇数）
    save_original: bool = False            # 是否在输出目录保留原始文件副本
    output_suffix: str = "_anon"           # 匿名化文件名后缀


@dataclass
class DesensitizeConfig:
    """脱敏模块整体配置"""
    enabled: bool = True
    backend: str = "local_model"           # local_model | url_api | aliyun
    targets: list = field(default_factory=lambda: ["face", "license_plate"])
    local_model: LocalModelConfig = field(default_factory=LocalModelConfig)
    url_api: UrlApiConfig = field(default_factory=UrlApiConfig)
    aliyun: AliyunConfig = field(default_factory=AliyunConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


@dataclass
class FrameBundleConfig:
    """帧包模式配置"""
    format: str = "zip"                    # zip | directory


@dataclass
class McapConfig:
    """MCAP 格式配置"""
    compression: str = "lz4"              # none | lz4 | zstd
    embed_small_files: bool = True         # 小文件（CSV/JSON）内嵌消息体
    embed_size_limit_kb: int = 64          # 超过此大小改为引用路径
    profile: str = "x-robotdata"          # MCAP profile 字段


@dataclass
class AlignConfig:
    """时空对齐模块配置"""
    enabled: bool = False
    mode: str = "frame_bundle"             # frame_bundle | mcap
    reference_modality: str = "lidar"      # 参考模态（时间戳基准）
    tolerance_ms: int = 100                # 最大时间偏差（ms）
    output_dir: str = "./aligned"          # 输出目录
    frame_bundle: FrameBundleConfig = field(default_factory=FrameBundleConfig)
    mcap: McapConfig = field(default_factory=McapConfig)


@dataclass
class PreprocessConfig:
    """预处理流水线顶层配置"""
    desensitize: DesensitizeConfig = field(default_factory=DesensitizeConfig)
    align: AlignConfig = field(default_factory=AlignConfig)


# ─────────────────────────────────────────────────────────────────
# 环境变量展开
# ─────────────────────────────────────────────────────────────────

_ENV_RE = re.compile(r"\$\{([^}]+)\}")


def _expand_env(obj: Any) -> Any:
    """递归展开 dict/list/str 中的 ${ENV_VAR} 占位符"""
    if isinstance(obj, str):
        def _replace(m: re.Match) -> str:
            return os.environ.get(m.group(1), m.group(0))
        return _ENV_RE.sub(_replace, obj)
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    return obj


# ─────────────────────────────────────────────────────────────────
# dict → dataclass 递归转换
# ─────────────────────────────────────────────────────────────────

def _from_dict(cls, data: dict):
    """将 dict 转为 dataclass，支持嵌套"""
    import dataclasses
    if not dataclasses.is_dataclass(cls):
        return data
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        val = data[f.name]
        # 取 field 的实际类型（去掉 Optional 等包装）
        ftype = f.type if not isinstance(f.type, str) else None
        # 简单处理：如果 val 是 dict 且目标类型是 dataclass，则递归
        if isinstance(val, dict) and hasattr(f.default_factory, '__call__'):
            try:
                inner_cls = f.default_factory.__class__  # noqa: fallthrough
            except Exception:
                pass
            # 通过 default_factory() 推断类型
            try:
                sample = f.default_factory()
                if dataclasses.is_dataclass(sample):
                    val = _from_dict(type(sample), val)
            except Exception:
                pass
        kwargs[f.name] = val
    return cls(**kwargs)


def _nested_update(base: dict, override: dict) -> dict:
    """深度合并两个 dict（override 覆盖 base）"""
    result = deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _nested_update(result[k], v)
        else:
            result[k] = v
    return result


# ─────────────────────────────────────────────────────────────────
# 公开 API
# ─────────────────────────────────────────────────────────────────

def default_config() -> PreprocessConfig:
    """返回默认配置（本地模型 + 对齐关闭）"""
    return PreprocessConfig()


def load_config(path: str) -> PreprocessConfig:
    """
    从 YAML 文件加载配置，支持 ${ENV_VAR} 环境变量展开。

    YAML 结构：
        preprocess:
          desensitize:
            backend: local_model
            ...
          align:
            enabled: false
            ...

    缺失字段自动使用默认值。

    示例：
        cfg = load_config("preprocess_config.yaml")
        print(cfg.desensitize.backend)       # "local_model"
        print(cfg.align.enabled)             # False
    """
    if not _HAS_YAML:
        raise ImportError("请先安装 PyYAML：pip install PyYAML")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    raw = _expand_env(raw)
    preprocess_dict = raw.get("preprocess", {})

    cfg = default_config()
    d_cfg_dict = preprocess_dict.get("desensitize", {})
    a_cfg_dict = preprocess_dict.get("align", {})

    # 脱敏配置
    if d_cfg_dict:
        d = cfg.desensitize
        d.enabled = d_cfg_dict.get("enabled", d.enabled)
        d.backend  = d_cfg_dict.get("backend",  d.backend)
        d.targets  = d_cfg_dict.get("targets",  d.targets)
        # 子配置
        _apply_sub(d.local_model, d_cfg_dict.get("local_model", {}))
        _apply_sub(d.url_api,     d_cfg_dict.get("url_api",     {}))
        _apply_sub(d.aliyun,      d_cfg_dict.get("aliyun",      {}))
        _apply_sub(d.output,      d_cfg_dict.get("output",      {}))

    # 对齐配置
    if a_cfg_dict:
        a = cfg.align
        a.enabled             = a_cfg_dict.get("enabled",             a.enabled)
        a.mode                = a_cfg_dict.get("mode",                a.mode)
        a.reference_modality  = a_cfg_dict.get("reference_modality",  a.reference_modality)
        a.tolerance_ms        = a_cfg_dict.get("tolerance_ms",        a.tolerance_ms)
        a.output_dir          = a_cfg_dict.get("output_dir",          a.output_dir)
        _apply_sub(a.frame_bundle, a_cfg_dict.get("frame_bundle", {}))
        _apply_sub(a.mcap,         a_cfg_dict.get("mcap",         {}))

    return cfg


def _apply_sub(obj, d: dict) -> None:
    """将 dict 中的键值浅写入 dataclass 实例"""
    for k, v in d.items():
        if hasattr(obj, k):
            setattr(obj, k, v)


def save_config(cfg: PreprocessConfig, path: str) -> None:
    """
    将配置序列化为 YAML 文件（可用于生成配置模板）。

    示例：
        cfg = default_config()
        save_config(cfg, "preprocess_config.yaml")
    """
    if not _HAS_YAML:
        raise ImportError("请先安装 PyYAML：pip install PyYAML")

    import dataclasses
    data = {"preprocess": dataclasses.asdict(cfg)}
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
