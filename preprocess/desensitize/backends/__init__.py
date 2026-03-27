"""
脱敏后端集合
通过 build_backend(config) 工厂函数按配置创建对应后端实例。
"""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...config import DesensitizeConfig
    from ..base import DesensitizeBackend


def build_backend(config: "DesensitizeConfig") -> "DesensitizeBackend":
    """
    工厂函数：根据 config.backend 创建对应后端实例。

    参数：
        config: DesensitizeConfig

    返回：
        DesensitizeBackend 实例

    异常：
        ValueError:  backend 名称非法
        ImportError: 后端依赖包未安装

    示例：
        from preprocess.config import default_config
        from preprocess.desensitize.backends import build_backend

        cfg = default_config()
        backend = build_backend(cfg.desensitize)
    """
    name = config.backend

    if name == "local_model":
        from .local_model import LocalModelBackend
        return LocalModelBackend(targets=config.targets, config=config.local_model)

    elif name == "url_api":
        from .url_api import UrlApiBackend
        return UrlApiBackend(targets=config.targets, config=config.url_api)

    elif name == "aliyun":
        from .aliyun import AliyunBackend
        return AliyunBackend(targets=config.targets, config=config.aliyun)

    else:
        raise ValueError(
            f"未知脱敏后端: '{name}'，合法值: local_model | url_api | aliyun"
        )
