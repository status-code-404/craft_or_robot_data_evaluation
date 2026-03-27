"""
帧包对齐输出
============
将 TimestampAligner 对齐结果打包为 zip 文件或目录结构。

每个 AlignedGroup 输出为：
    zip  模式：{output_dir}/{ref_ts_ms}.zip      （内含各模态文件）
    dir  模式：{output_dir}/{ref_ts_ms}/          （子目录，含各模态文件的副本）

同时生成 bundle_manifest.json 记录所有帧组的元数据。

使用示例：
    from upload.naming.timestamp_aligner import TimestampAligner
    from preprocess.align.frame_bundle import FrameBundler
    from preprocess.config import FrameBundleConfig

    aligner = TimestampAligner()
    aligner.load_session("/data/session_bot01_xxx")
    groups = aligner.align(tolerance_ms=100, reference_modality="lidar")

    bundler = FrameBundler(config=FrameBundleConfig(format="zip"))
    result = bundler.build(groups, output_dir="./aligned")
    print(f"生成 {result['bundle_count']} 个帧包")
    print(f"清单文件: {result['manifest_path']}")
"""
from __future__ import annotations

import json
import os
import shutil
import zipfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...upload.naming.timestamp_aligner import AlignedGroup
    from ..config import FrameBundleConfig


@dataclass
class BundleResult:
    """build() 的返回值"""
    output_dir: str
    bundle_count: int
    complete_count: int          # 所有模态都有匹配的帧组数
    incomplete_count: int
    manifest_path: str
    bundle_paths: list[str] = field(default_factory=list)


class FrameBundler:
    """
    多模态帧包打包器。

    zip 模式（默认）：
        每个对齐帧组打成一个 .zip 文件，zip 内文件保持原始文件名。
        适合：按帧下游处理、网络传输。

    directory 模式：
        每个对齐帧组复制到以时间戳命名的子目录。
        适合：本地调试、手动检查。

    示例（zip 模式）：
        bundler = FrameBundler(FrameBundleConfig(format="zip"))
        result = bundler.build(groups, "./aligned_zips")

    示例（目录模式）：
        bundler = FrameBundler(FrameBundleConfig(format="directory"))
        result = bundler.build(groups, "./aligned_dirs")
    """

    def __init__(self, config: "FrameBundleConfig") -> None:
        self._config = config

    def build(
        self,
        groups: "list[AlignedGroup]",
        output_dir: str,
    ) -> BundleResult:
        """
        将对齐帧组打包输出。

        参数：
            groups:     TimestampAligner.align() 返回的对齐帧组列表
            output_dir: 输出目录（自动创建）

        返回：
            BundleResult 包含输出路径、统计信息和清单路径
        """
        os.makedirs(output_dir, exist_ok=True)
        bundle_paths: list[str] = []
        manifest_entries: list[dict] = []

        for group in groups:
            if self._config.format == "zip":
                bundle_path = self._build_zip(group, output_dir)
            else:
                bundle_path = self._build_directory(group, output_dir)

            bundle_paths.append(bundle_path)
            manifest_entries.append(self._group_to_manifest(group, bundle_path))

        # 写入清单文件
        manifest_path = os.path.join(output_dir, "bundle_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({
                "format":   self._config.format,
                "total":    len(groups),
                "complete": sum(1 for g in groups if g.is_complete),
                "bundles":  manifest_entries,
            }, f, ensure_ascii=False, indent=2)

        complete = sum(1 for g in groups if g.is_complete)
        return BundleResult(
            output_dir=output_dir,
            bundle_count=len(groups),
            complete_count=complete,
            incomplete_count=len(groups) - complete,
            manifest_path=manifest_path,
            bundle_paths=bundle_paths,
        )

    def _build_zip(self, group: "AlignedGroup", output_dir: str) -> str:
        """将一个帧组打成 zip"""
        zip_name = f"{group.ref_ts_ms}.zip"
        zip_path = os.path.join(output_dir, zip_name)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            # 写入各模态文件
            for modality, frame_entry in group.frames.items():
                arcname = f"{modality}/{frame_entry.filename}"
                zf.write(frame_entry.path, arcname=arcname)
            # 写入帧组元数据
            meta = self._group_to_manifest(group, zip_name)
            zf.writestr("meta.json", json.dumps(meta, ensure_ascii=False, indent=2))
        return zip_path

    def _build_directory(self, group: "AlignedGroup", output_dir: str) -> str:
        """将一个帧组复制到子目录"""
        bundle_dir = os.path.join(output_dir, str(group.ref_ts_ms))
        os.makedirs(bundle_dir, exist_ok=True)
        for modality, frame_entry in group.frames.items():
            mod_dir = os.path.join(bundle_dir, modality)
            os.makedirs(mod_dir, exist_ok=True)
            shutil.copy2(frame_entry.path, os.path.join(mod_dir, frame_entry.filename))
        # 写入元数据
        meta = self._group_to_manifest(group, bundle_dir)
        with open(os.path.join(bundle_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return bundle_dir

    @staticmethod
    def _group_to_manifest(group: "AlignedGroup", bundle_path: str) -> dict:
        """将 AlignedGroup 转为清单条目 dict"""
        return {
            "ref_ts_ms":     group.ref_ts_ms,
            "bundle_path":   bundle_path,
            "is_complete":   group.is_complete,
            "missing":       group.missing,
            "max_offset_ms": group.max_offset_ms,
            "frames": {
                mod: {
                    "filename":     fe.filename,
                    "path":         fe.path,
                    "timestamp_ms": fe.timestamp_ms,
                    "offset_ms":    abs(fe.timestamp_ms - group.ref_ts_ms),
                }
                for mod, fe in group.frames.items()
            },
        }
