"""
预处理流水线主入口
==================
统一编排脱敏 + 时空对齐两个处理阶段。

使用示例（代码）：
    from preprocess.config import load_config, default_config
    from preprocess.pipeline import PreprocessPipeline

    # 从配置文件加载
    cfg = load_config("preprocess_config.yaml")
    pipeline = PreprocessPipeline(cfg)
    result = pipeline.run(
        session_dir="/data/session_bot01_20260327T103000",
        output_dir="./output",
    )
    print(result.summary())

使用示例（CLI）：
    python -m preprocess.pipeline \\
        --session /data/session_bot01_xxx \\
        --output ./output \\
        --config preprocess_config.yaml

只做脱敏（不对齐）：
    cfg = default_config()
    cfg.desensitize.enabled = True
    cfg.align.enabled = False
    pipeline = PreprocessPipeline(cfg)
    result = pipeline.run(session_dir, output_dir)

只做对齐（不脱敏）：
    cfg = default_config()
    cfg.desensitize.enabled = False
    cfg.align.enabled = True
    cfg.align.mode = "mcap"
    pipeline = PreprocessPipeline(cfg)
    result = pipeline.run(session_dir, output_dir)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from .config import PreprocessConfig, default_config, load_config


# ─────────────────────────────────────────────────────────────────
# 图片/点云 模态判断（基于文件扩展名）
# ─────────────────────────────────────────────────────────────────

_IMAGE_EXTS     = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
_POINTCLOUD_EXTS = {".pcd", ".ply", ".bin", ".las", ".xyz"}


# ─────────────────────────────────────────────────────────────────
# 结果数据模型
# ─────────────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    """pipeline.run() 的返回值"""
    session_dir: str
    output_dir: str
    duration_sec: float = 0.0

    # 脱敏统计
    desensitize_enabled: bool = False
    total_image_files: int = 0
    desensitized_count: int = 0      # 成功处理的图片数
    sensitive_count: int = 0         # 包含敏感内容的图片数
    total_pc_files: int = 0
    pc_skipped: int = 0              # 点云暂为 stub，均计为 skipped

    # 对齐统计
    align_enabled: bool = False
    align_mode: str = ""
    aligned_groups: int = 0
    complete_groups: int = 0
    align_output_path: str = ""

    issues: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "预处理流水线结果",
            "=" * 50,
            f"Session : {self.session_dir}",
            f"输出目录: {self.output_dir}",
            f"耗时    : {self.duration_sec:.2f}s",
            "",
        ]
        if self.desensitize_enabled:
            lines += [
                "[ 脱敏 ]",
                f"  图片文件   : {self.total_image_files}",
                f"  成功处理   : {self.desensitized_count}",
                f"  含敏感内容 : {self.sensitive_count}",
                f"  点云文件   : {self.total_pc_files}（stub，已跳过）",
            ]
        if self.align_enabled:
            lines += [
                "",
                "[ 时空对齐 ]",
                f"  模式       : {self.align_mode}",
                f"  帧组总数   : {self.aligned_groups}",
                f"  完整对齐   : {self.complete_groups}",
                f"  输出路径   : {self.align_output_path}",
            ]
        if self.issues:
            lines += ["", "[ 问题 ]"]
            for issue in self.issues[:10]:
                lines.append(f"  ! {issue}")
        lines.append("=" * 50)
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────
# 主流水线
# ─────────────────────────────────────────────────────────────────

class PreprocessPipeline:
    """
    预处理流水线。

    两个处理阶段（均可通过配置独立开关）：
      1. 脱敏（desensitize）：对图片生成 mask + 匿名化图，点云预留接口
      2. 时空对齐（align）：frame_bundle（zip）或 mcap 格式输出

    示例：
        cfg = load_config("preprocess_config.yaml")
        pipeline = PreprocessPipeline(cfg)
        result = pipeline.run("/data/session_bot01_xxx", "./output")
        print(result.summary())
    """

    def __init__(self, config: PreprocessConfig) -> None:
        self._cfg = config

    def run(self, session_dir: str, output_dir: str) -> PipelineResult:
        """
        执行预处理流水线。

        参数：
            session_dir: 输入 Session 目录（包含命名合规的多模态文件）
            output_dir:  输出根目录

        返回：
            PipelineResult 包含处理统计和输出路径
        """
        t0 = time.monotonic()
        os.makedirs(output_dir, exist_ok=True)

        result = PipelineResult(
            session_dir=session_dir,
            output_dir=output_dir,
            desensitize_enabled=self._cfg.desensitize.enabled,
            align_enabled=self._cfg.align.enabled,
            align_mode=self._cfg.align.mode,
        )

        # ── Phase 1: 脱敏 ─────────────────────────────────────────
        if self._cfg.desensitize.enabled:
            self._run_desensitize(session_dir, output_dir, result)

        # ── Phase 2: 时空对齐 ────────────────────────────────────
        if self._cfg.align.enabled:
            self._run_align(session_dir, output_dir, result)

        result.duration_sec = round(time.monotonic() - t0, 3)
        return result

    # ── 脱敏 ──────────────────────────────────────────────────────

    def _run_desensitize(
        self, session_dir: str, output_dir: str, result: PipelineResult
    ) -> None:
        """扫描 session_dir，对图片和点云分别做脱敏处理"""
        backend = self._build_backend()
        if backend is None:
            result.issues.append("无法构建脱敏后端，脱敏阶段跳过")
            return

        from .desensitize.processors.image import ImageDesensitizer, IMAGE_EXTENSIONS
        from .desensitize.processors.pointcloud import PointCloudDesensitizer

        img_processor = ImageDesensitizer(backend=backend, config=self._cfg.desensitize.output)
        pc_processor  = PointCloudDesensitizer()

        anon_dir = os.path.join(output_dir, "desensitized")
        os.makedirs(anon_dir, exist_ok=True)

        from pathlib import Path
        for entry in sorted(Path(session_dir).iterdir()):
            if not entry.is_file():
                continue
            ext = entry.suffix.lower()

            if ext in IMAGE_EXTENSIONS:
                result.total_image_files += 1
                try:
                    mask = img_processor.process(str(entry), anon_dir)
                    result.desensitized_count += 1
                    if mask.has_sensitive:
                        result.sensitive_count += 1
                except Exception as e:
                    result.issues.append(f"图片脱敏失败 {entry.name}: {e}")

            elif ext in _POINTCLOUD_EXTS:
                result.total_pc_files += 1
                try:
                    pc_processor.process(str(entry), anon_dir)
                    result.pc_skipped += 1  # 当前 stub，标记为 skipped
                except Exception as e:
                    result.issues.append(f"点云脱敏失败 {entry.name}: {e}")

    def _build_backend(self):
        """根据配置构建脱敏后端实例"""
        d = self._cfg.desensitize
        try:
            if d.backend == "local_model":
                from .desensitize.backends.local_model import LocalModelBackend
                backend = LocalModelBackend(targets=d.targets, config=d.local_model)
                backend.warmup()
                return backend

            elif d.backend == "url_api":
                from .desensitize.backends.url_api import UrlApiBackend
                return UrlApiBackend(targets=d.targets, config=d.url_api)

            elif d.backend == "aliyun":
                from .desensitize.backends.aliyun import AliyunBackend
                return AliyunBackend(targets=d.targets, config=d.aliyun)

            else:
                raise ValueError(f"未知后端: {d.backend}，合法值: local_model | url_api | aliyun")

        except ImportError as e:
            raise ImportError(f"后端 '{d.backend}' 缺少依赖: {e}")

    # ── 时空对齐 ──────────────────────────────────────────────────

    def _run_align(
        self, session_dir: str, output_dir: str, result: PipelineResult
    ) -> None:
        """扫描 session_dir，对多模态文件做时空对齐并输出"""
        import sys
        # 保证 upload 包可导入（E:\homework 需在 sys.path 中）
        homework_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if homework_dir not in sys.path:
            sys.path.insert(0, homework_dir)

        try:
            from upload.naming.timestamp_aligner import TimestampAligner
        except ImportError:
            result.issues.append("无法导入 upload.naming.timestamp_aligner，对齐阶段跳过")
            return

        a = self._cfg.align
        aligner = TimestampAligner()
        aligner.load_session(session_dir)

        groups = aligner.align(
            tolerance_ms=a.tolerance_ms,
            reference_modality=a.reference_modality,
        )

        result.aligned_groups = len(groups)
        result.complete_groups = sum(1 for g in groups if g.is_complete)

        align_out = a.output_dir if os.path.isabs(a.output_dir) else os.path.join(output_dir, "aligned")
        os.makedirs(align_out, exist_ok=True)

        if a.mode == "frame_bundle":
            from .align.frame_bundle import FrameBundler
            bundler = FrameBundler(a.frame_bundle)
            bundle_result = bundler.build(groups, align_out)
            result.align_output_path = bundle_result.manifest_path

        elif a.mode == "mcap":
            from .align.mcap_writer import McapAlignWriter
            writer = McapAlignWriter(a.mcap)
            mcap_path = os.path.join(align_out, "aligned.mcap")
            write_result = writer.write(groups, mcap_path)
            result.align_output_path = write_result["output_path"]

        else:
            result.issues.append(f"未知对齐模式: {a.mode}，合法值: frame_bundle | mcap")


# ─────────────────────────────────────────────────────────────────
# CLI 入口
# ─────────────────────────────────────────────────────────────────

def _main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="预处理流水线：脱敏 + 时空对齐")
    parser.add_argument("--session", required=True, help="Session 目录路径")
    parser.add_argument("--output",  required=True, help="输出目录路径")
    parser.add_argument("--config",  default="",    help="配置文件路径（.yaml）")
    parser.add_argument("--backend", default="",    help="覆盖脱敏后端（local_model|url_api|aliyun）")
    parser.add_argument("--no-desensitize", action="store_true", help="跳过脱敏阶段")
    parser.add_argument("--align",          action="store_true", help="启用时空对齐")
    parser.add_argument("--align-mode",     default="",         help="对齐模式（frame_bundle|mcap）")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else default_config()

    if args.no_desensitize:
        cfg.desensitize.enabled = False
    if args.backend:
        cfg.desensitize.backend = args.backend
    if args.align:
        cfg.align.enabled = True
    if args.align_mode:
        cfg.align.mode = args.align_mode

    pipeline = PreprocessPipeline(cfg)
    result = pipeline.run(session_dir=args.session, output_dir=args.output)
    print(result.summary())


if __name__ == "__main__":
    _main()
