"""
数据类型注册表（插件系统核心）

支持两种注册方式：
  1. 装饰器：@DataTypeRegistry.register
  2. 手动：DataTypeRegistry.register_class(MyCleanerClass)

内置 Cleaner 会在模块导入时自动注册。
用户自定义 Cleaner 可通过任意方式注册。
"""
from __future__ import annotations
import os
import importlib
import importlib.util
from typing import Type, Optional
from pathlib import Path

from base_cleaner import BaseDataCleaner, DataType, ValidationResult


class DataTypeRegistry:
    """
    全局数据类型注册表（单例）
    映射：扩展名 → Cleaner 类列表（同一扩展名可能有多个 Cleaner，按优先级排序）
    """

    _instance: Optional["DataTypeRegistry"] = None
    _cleaners: dict[str, list[Type[BaseDataCleaner]]] = {}   # ext → [Cleaner, ...]
    _type_map:  dict[DataType, list[Type[BaseDataCleaner]]] = {}  # DataType → [Cleaner, ...]

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # ── 注册 ────────────────────────────────────────────────────────

    @classmethod
    def register(cls, cleaner_cls: Type[BaseDataCleaner]) -> Type[BaseDataCleaner]:
        """装饰器 / 直接调用均可"""
        for ext in cleaner_cls.SUPPORTED_EXTENSIONS:
            ext = ext.lower()
            cls._cleaners.setdefault(ext, [])
            # 避免重复注册
            if cleaner_cls not in cls._cleaners[ext]:
                cls._cleaners[ext].append(cleaner_cls)

        dtype = cleaner_cls.DATA_TYPE
        cls._type_map.setdefault(dtype, [])
        if cleaner_cls not in cls._type_map[dtype]:
            cls._type_map[dtype].append(cleaner_cls)

        return cleaner_cls   # 装饰器必须返回原类

    @classmethod
    def register_class(cls, cleaner_cls: Type[BaseDataCleaner]):
        """手动注册（与 register 等价）"""
        cls.register(cleaner_cls)

    # ── 查找 ────────────────────────────────────────────────────────

    @classmethod
    def find_cleaner(cls, file_path: str) -> Optional[BaseDataCleaner]:
        """
        根据文件路径找到最合适的 Cleaner 实例。
        策略：
          1. 通过文件扩展名查找候选列表
          2. 逐个调用 validate()，返回第一个通过验证的
        """
        ext = os.path.splitext(file_path)[1].lower()
        candidates = cls._cleaners.get(ext, [])

        for cleaner_cls in candidates:
            cleaner = cleaner_cls()
            try:
                result = cleaner.validate(file_path)
                if result.is_valid:
                    return cleaner
            except Exception:
                continue  # 这个 Cleaner 无法处理，尝试下一个

        return None

    @classmethod
    def find_cleaner_by_type(cls, dtype: DataType) -> Optional[BaseDataCleaner]:
        """直接按数据类型获取 Cleaner（取第一个注册的）"""
        cleaners = cls._type_map.get(dtype, [])
        return cleaners[0]() if cleaners else None

    @classmethod
    def list_supported_extensions(cls) -> dict[str, list[str]]:
        """返回所有支持的扩展名 → 数据类型名映射（用于 UI 展示）"""
        result = {}
        for ext, cleaner_list in cls._cleaners.items():
            result[ext] = [c.DATA_TYPE.value for c in cleaner_list]
        return result

    @classmethod
    def list_registered_types(cls) -> list[dict]:
        """返回所有已注册数据类型的信息（用于 UI 展示）"""
        info = []
        for dtype, cleaner_list in cls._type_map.items():
            for cls_ in cleaner_list:
                info.append({
                    "data_type": dtype.value,
                    "display_name": cls_.DISPLAY_NAME or dtype.value,
                    "description": cls_.DESCRIPTION,
                    "extensions": cls_.SUPPORTED_EXTENSIONS,
                    "class": cls_.__name__,
                    "module": cls_.__module__,
                })
        return info

    # ── 插件加载 ────────────────────────────────────────────────────

    @classmethod
    def load_plugins_from_dir(cls, plugin_dir: str):
        """
        从目录中动态加载所有 Python 插件文件。
        文件中继承了 BaseDataCleaner 的类会被自动注册。

        用法：
            registry.load_plugins_from_dir("./my_cleaners")
        """
        plugin_path = Path(plugin_dir)
        if not plugin_path.is_dir():
            raise FileNotFoundError(f"插件目录不存在: {plugin_dir}")

        for py_file in plugin_path.glob("*.py"):
            if py_file.name.startswith("_"):
                continue
            spec = importlib.util.spec_from_file_location(py_file.stem, py_file)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

                # 扫描模块中的 BaseDataCleaner 子类并注册
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if (isinstance(attr, type)
                            and issubclass(attr, BaseDataCleaner)
                            and attr is not BaseDataCleaner
                            and attr.SUPPORTED_EXTENSIONS):
                        cls.register(attr)

    @classmethod
    def load_builtin_cleaners(cls):
        """加载所有内置 Cleaner（upload/cleaners/ 目录下的模块）"""
        builtin_dir = Path(__file__).parent / "cleaners"
        for py_file in sorted(builtin_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            module_name = f"cleaners.{py_file.stem}"
            try:
                importlib.import_module(module_name)
            except Exception as e:
                print(f"[Registry] 加载内置模块 {module_name} 失败: {e}")


# 全局单例
registry = DataTypeRegistry()
