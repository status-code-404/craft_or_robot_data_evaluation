"""
run_score.py — 多视角视频/图片打分验收脚本
==========================================
支持将多个视频或图片文件（不同视角）作为一个 Session 打分，
输出控制台摘要 + 自包含 HTML 报告。

用法：
    # 单个视频
    python run_score.py video.mp4

    # 多个视频/图片（不同视角）
    python run_score.py cam0.mp4 cam1.mp4 cam2.jpg top_view.mp4

    # 从文件列表（每行一个路径）
    python run_score.py --filelist my_files.txt

    # Session 目录（已有标准命名文件）
    python run_score.py --session path/to/session_dir

    # 指定输出和选项
    python run_score.py cam0.mp4 cam1.mp4 --output ./reports --robot-id bot01 --open
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}


def main():
    parser = argparse.ArgumentParser(
        description="机器人数据质量评分 + HTML 报告生成（支持多视角视频/图片）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "files", nargs="*",
        help="视频/图片文件路径（可多个，不同视角）"
    )
    parser.add_argument("--filelist",  help="文件列表文本（每行一个路径）")
    parser.add_argument("--session",   help="已有 Session 目录（含多模态数据）")
    parser.add_argument("--output",    default="./scoring_output",
                        help="报告输出目录（默认 ./scoring_output）")
    parser.add_argument("--robot-id",  default="robot01",
                        help="Robot ID（默认 robot01）")
    parser.add_argument("--session-id", default="",
                        help="Session ID（默认自动生成）")
    parser.add_argument("--config",    default="",
                        help="评分配置 YAML 文件（可选）")
    parser.add_argument("--open",      action="store_true",
                        help="生成后自动在浏览器打开报告")
    args = parser.parse_args()

    # ── 收集输入文件列表 ─────────────────────────────────────────────
    input_files: list[str] = list(args.files or [])
    if args.filelist:
        with open(args.filelist, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    input_files.append(line)

    has_files   = bool(input_files)
    has_session = bool(args.session)

    if not has_files and not has_session:
        parser.error("请提供文件路径（直接跟在命令后）、--filelist 或 --session 之一")
    if has_files and has_session:
        parser.error("文件路径与 --session 互斥，只提供其中一个")

    # ── 加载配置 ─────────────────────────────────────────────────────
    homework_dir = str(Path(__file__).parent.resolve())
    if homework_dir not in sys.path:
        sys.path.insert(0, homework_dir)

    from scoring.config import default_scoring_config, load_scoring_config
    cfg = load_scoring_config(args.config) if args.config else default_scoring_config()

    # ── 准备 Session 目录 ─────────────────────────────────────────────
    _tmpdir: str | None = None
    if has_files:
        session_dir, _tmpdir = _prepare_session_from_files(
            input_files, args.robot_id, args.session_id
        )
        # 输入只有视频/图片时，仅期望 video 模态，避免完整性评分偏低
        if all(Path(f).suffix.lower() in _VIDEO_EXTS | _IMAGE_EXTS for f in input_files):
            cfg.expected_modalities = ["video"]
    else:
        session_dir = str(Path(args.session).resolve())

    print(f"[scoring] Session 目录: {session_dir}")
    print(f"[scoring] 报告输出目录: {args.output}")
    if has_files:
        print(f"[scoring] 输入文件 ({len(input_files)} 个):")
        for fp in input_files:
            print(f"    {fp}")
    print("[scoring] 正在打分（各维度并行执行）...\n")

    # ── 执行打分 ─────────────────────────────────────────────────────
    t0 = time.monotonic()
    from scoring.scorer import DataScorer
    from scoring.report import ReportGenerator

    scorer = DataScorer(cfg)
    try:
        report = scorer.score(session_dir)
    finally:
        if _tmpdir and Path(_tmpdir).exists():
            shutil.rmtree(_tmpdir, ignore_errors=True)

    elapsed = round(time.monotonic() - t0, 1)

    # ── 控制台摘要 ───────────────────────────────────────────────────
    _print_report_summary(report, elapsed)

    # ── 生成 HTML 报告 ───────────────────────────────────────────────
    html_path = ReportGenerator(cfg).generate(report, args.output)
    print(f"[报告] 已生成: {html_path}")
    print(f"[报告] 文件大小: {os.path.getsize(html_path):,} bytes")

    if args.open:
        import webbrowser
        webbrowser.open(f"file:///{html_path.replace(os.sep, '/')}")
        print("[报告] 已在浏览器中打开")

    return html_path


# ─────────────────────────────────────────────────────────────────────────────
# 内部工具
# ─────────────────────────────────────────────────────────────────────────────

def _prepare_session_from_files(
    file_paths: list[str],
    robot_id: str,
    session_id: str = "",
) -> tuple[str, str]:
    """
    将多个视频/图片文件放入临时 Session 目录（按命名规范重命名），
    返回 (session_dir, tmpdir)。

    多个文件被视为同一 Session 的不同视角/帧，modality 统一为 video/rgb，
    index 依次递增（000000, 000001, ...）。
    """
    if not session_id:
        session_id = f"s{int(time.time() * 1000) % 10_000_000:07d}"

    tmpdir = tempfile.mkdtemp(prefix="scoring_session_")
    session_dir = os.path.join(tmpdir, f"session_{robot_id}_{session_id}")
    os.makedirs(session_dir)

    start_ms = int(time.time() * 1000)

    for idx, fpath in enumerate(file_paths):
        fpath = str(Path(fpath).resolve())
        if not Path(fpath).exists():
            print(f"  [警告] 文件不存在，跳过: {fpath}")
            continue
        ext = Path(fpath).suffix.lower()
        if ext in _VIDEO_EXTS:
            modality = "video"
        elif ext in _IMAGE_EXTS:
            modality = "rgb"
        else:
            print(f"  [警告] 不支持的格式，跳过: {fpath}")
            continue

        # 每个文件的时间戳偏移 1 秒，区分不同视角
        file_ms = start_ms + idx * 1000
        dst_name = f"{robot_id}_{session_id}_{modality}_{idx:06d}_{file_ms}{ext}"
        dst_path = os.path.join(session_dir, dst_name)
        shutil.copy2(fpath, dst_path)
        print(f"  [准备] {Path(fpath).name} -> {dst_name}")

    return session_dir, tmpdir


def _print_report_summary(report, elapsed: float):
    """控制台打印评分摘要（ASCII 安全）"""
    grade_bar = {"A": "[*****]", "B": "[**** ]", "C": "[***  ]", "D": "[**   ]", "F": "[*    ]"}
    bar = grade_bar.get(report.grade, "[     ]")

    w = 62
    print("=" * w)
    print(f"  Score: {report.overall_score:.1f}/100   {bar}   Grade: {report.grade}")
    print(f"  Session: {report.session_id}   Robot: {report.robot_id}")
    print(f"  Time: {elapsed}s")
    print("=" * w)
    print(f"  {'Metric':<14} {'Score':>6}  {'Weight':>6}  Status")
    print("-" * w)

    status_label = {
        "good":    "good",
        "warning": "warning",
        "bad":     "needs improvement",
        "skip":    "skip (no data)",
    }
    for m in report.metrics:
        score_str = f"{m.score:.1f}" if m.score >= 0 else "  --"
        weight_str = f"{m.weight:.0%}"
        label = status_label.get(m.status, m.status)
        name = m.name
        print(f"  {name:<14} {score_str:>6}  {weight_str:>6}  {label}")

    print("-" * w)

    # 建议（ASCII safe）
    if report.recommendations:
        print("\n  Recommendations:")
        for r in report.recommendations[:5]:
            try:
                r_safe = r.encode("ascii", "replace").decode("ascii")
            except Exception:
                r_safe = repr(r)
            print(f"    - {r_safe}")
    print()


if __name__ == "__main__":
    main()
