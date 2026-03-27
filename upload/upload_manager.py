"""
上传管理器
负责：接收文件 → 类型识别 → 路由到对应 Cleaner → 返回清洗结果
"""
from __future__ import annotations
import os
import uuid
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

from base_cleaner import DataType, CleanResult, CleanStatus, ValidationResult
from registry import DataTypeRegistry, registry


@dataclass
class UploadRecord:
    """单次上传的完整记录（可持久化为 JSON）"""
    upload_id: str
    timestamp: str
    original_path: str
    original_filename: str
    file_size_mb: float
    file_hash_md5: str
    detected_type: str           # DataType.value
    output_dir: str
    status: str                  # CleanStatus.value
    clean_result: Optional[dict] = None
    error_message: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


class UploadManager:
    """
    数据上传管理器

    用法：
        manager = UploadManager(output_base_dir="./cleaned_data")
        result = manager.ingest("/path/to/robot_scan.pcd")
        print(result.status)

    支持单文件和批量上传。
    会自动识别数据类型并路由到对应的 Cleaner 模块。
    """

    def __init__(
        self,
        output_base_dir: str = "./cleaned_data",
        plugin_dirs: list[str] | None = None,
        auto_load_builtins: bool = True,
    ):
        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)

        # 加载内置 Cleaner
        if auto_load_builtins:
            registry.load_builtin_cleaners()

        # 加载自定义插件目录
        for d in (plugin_dirs or []):
            registry.load_plugins_from_dir(d)

        # 上传历史（内存中，可选持久化到数据库）
        self._upload_history: list[UploadRecord] = []

    # ── 主入口 ───────────────────────────────────────────────────────

    def ingest(
        self,
        file_path: str,
        data_type_hint: DataType | None = None,
        clean_config: dict | None = None,
    ) -> CleanResult:
        """
        处理单个文件上传。

        Args:
            file_path:        输入文件路径
            data_type_hint:   可选，手动指定数据类型（跳过自动识别）
            clean_config:     可选，覆盖默认清洗配置

        Returns:
            CleanResult
        """
        file_path = str(Path(file_path).resolve())

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        upload_id = str(uuid.uuid4())[:8]
        print(f"\n[Upload {upload_id}] 开始处理: {os.path.basename(file_path)}")

        # 1. 计算文件基本信息
        size_mb = round(os.path.getsize(file_path) / 1024 / 1024, 3)
        file_hash = self._md5(file_path)
        print(f"  大小: {size_mb} MB  MD5: {file_hash[:8]}...")

        # 2. 查找合适的 Cleaner
        cleaner = None
        if data_type_hint:
            cleaner = registry.find_cleaner_by_type(data_type_hint)
            if cleaner:
                print(f"  类型（手动指定）: {data_type_hint.value}")
        else:
            cleaner = registry.find_cleaner(file_path)
            if cleaner:
                print(f"  类型（自动识别）: {cleaner.DATA_TYPE.value}")

        if cleaner is None:
            ext = os.path.splitext(file_path)[1]
            supported = registry.list_supported_extensions()
            print(f"  ⚠️  不支持的文件类型: {ext}")
            print(f"  支持的扩展名: {list(supported.keys())}")

            result = CleanResult(
                status=CleanStatus.FAILED,
                data_type=DataType.UNKNOWN,
                input_path=file_path,
                output_path="",
                original_size_mb=size_mb,
            )
            result.add_issue("critical", "UNSUPPORTED_TYPE",
                             f"没有可处理 '{ext}' 文件的 Cleaner")
            self._record(upload_id, file_path, size_mb, file_hash,
                         DataType.UNKNOWN, "", result)
            return result

        # 3. 准备输出目录（按数据类型 + upload_id 分组）
        output_dir = self.output_base_dir / cleaner.DATA_TYPE.value / upload_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # 4. 合并配置
        config = cleaner.default_config()
        if clean_config:
            config.update(clean_config)

        # 5. 执行清洗
        print(f"  → 使用 {cleaner.__class__.__name__} 清洗...")
        try:
            result = cleaner.clean(file_path, str(output_dir), config)
            print(f"  ✓ 状态: {result.status.value}  "
                  f"问题: {result.critical_count} critical / {result.warning_count} warning")
        except Exception as e:
            result = CleanResult(
                status=CleanStatus.FAILED,
                data_type=cleaner.DATA_TYPE,
                input_path=file_path,
                output_path="",
                original_size_mb=size_mb,
            )
            result.add_issue("critical", "CLEANER_EXCEPTION", str(e))
            print(f"  ✗ 清洗异常: {e}")

        # 6. 记录
        self._record(upload_id, file_path, size_mb, file_hash,
                     cleaner.DATA_TYPE, str(output_dir), result)
        return result

    def ingest_batch(
        self,
        file_paths: list[str],
        clean_config: dict | None = None,
    ) -> list[CleanResult]:
        """批量上传"""
        results = []
        for fp in file_paths:
            try:
                results.append(self.ingest(fp, clean_config=clean_config))
            except Exception as e:
                print(f"[BatchUpload] 跳过 {fp}: {e}")
        return results

    # ── 查询 ────────────────────────────────────────────────────────

    def list_supported_types(self) -> list[dict]:
        """返回所有已注册数据类型的信息"""
        return registry.list_registered_types()

    def upload_history(self) -> list[UploadRecord]:
        return list(self._upload_history)

    def print_supported_types(self):
        """打印支持的数据类型（友好格式）"""
        types = registry.list_registered_types()
        print("\n支持的数据类型：")
        print(f"{'数据类型':<16} {'显示名称':<16} {'支持扩展名'}")
        print("─" * 60)
        for t in types:
            exts = ", ".join(t["extensions"])
            name = t["display_name"]
            print(f"{t['data_type']:<16} {name:<16} {exts}")

    # ── 内部 ────────────────────────────────────────────────────────

    def _record(self, upload_id, file_path, size_mb, file_hash,
                dtype, output_dir, result: CleanResult):
        record = UploadRecord(
            upload_id=upload_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            original_path=file_path,
            original_filename=os.path.basename(file_path),
            file_size_mb=size_mb,
            file_hash_md5=file_hash,
            detected_type=dtype.value,
            output_dir=output_dir,
            status=result.status.value,
            clean_result={
                "issues": [
                    {"severity": i.severity, "code": i.code,
                     "description": i.description, "auto_fixed": i.auto_fixed}
                    for i in result.issues
                ],
                "records_before": result.records_before,
                "records_after": result.records_after,
                "metadata": result.metadata,
            }
        )
        self._upload_history.append(record)

    @staticmethod
    def _md5(file_path: str, chunk_size: int = 8192) -> str:
        h = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                h.update(chunk)
        return h.hexdigest()
