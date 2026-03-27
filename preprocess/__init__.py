"""
preprocess — 数据预处理流水线
==============================
提供两个可独立开关的处理阶段：
  1. 脱敏（desensitize）：本地模型 / URL API / 阿里云，生成图片 mask + 匿名化图
  2. 时空对齐（align）：frame_bundle（zip）或 MCAP 格式（按配置决定）

快速开始：
    from preprocess.config import default_config
    from preprocess.pipeline import PreprocessPipeline

    cfg = default_config()
    cfg.desensitize.backend = "local_model"   # 默认
    cfg.align.enabled = True
    cfg.align.mode = "frame_bundle"            # "frame_bundle" 或 "mcap"

    pipeline = PreprocessPipeline(cfg)
    result = pipeline.run("/data/session_bot01_xxx", "./output")
    print(result.summary())

从配置文件加载：
    from preprocess.config import load_config
    cfg = load_config("preprocess_config.yaml")
    pipeline = PreprocessPipeline(cfg)
"""

from .config import (
    PreprocessConfig,
    DesensitizeConfig,
    AlignConfig,
    LocalModelConfig,
    UrlApiConfig,
    AliyunConfig,
    OutputConfig,
    FrameBundleConfig,
    McapConfig,
    load_config,
    default_config,
    save_config,
)
from .pipeline import PreprocessPipeline, PipelineResult

__all__ = [
    "PreprocessConfig",
    "DesensitizeConfig",
    "AlignConfig",
    "LocalModelConfig",
    "UrlApiConfig",
    "AliyunConfig",
    "OutputConfig",
    "FrameBundleConfig",
    "McapConfig",
    "load_config",
    "default_config",
    "save_config",
    "PreprocessPipeline",
    "PipelineResult",
]
