"""
HTML 报告生成器
===============
将 ScoreReport 渲染为自包含 HTML 报告文件。

特性：
- 完全自包含，无本地依赖，仅 Chart.js 从 CDN 加载
- 雷达图（各维度评分）+ 折线图（帧级评分曲线）
- 可展开/折叠的模块详情面板
- 缩略图 base64 内嵌（最高/最低分帧）
- 中文本地化，响应式布局
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import ScoringConfig
    from .metrics.base import ScoreReport, MetricResult


_STATUS_COLOR = {
    "good":    "#22c55e",
    "warning": "#f59e0b",
    "bad":     "#ef4444",
    "skip":    "#9ca3af",
}
_STATUS_LABEL = {
    "good": "优秀", "warning": "警告", "bad": "需改进", "skip": "跳过",
}
_GRADE_COLOR = {
    "A": "#22c55e", "B": "#84cc16", "C": "#f59e0b", "D": "#f97316", "F": "#ef4444",
}


class ReportGenerator:
    """
    HTML 报告生成器。

    示例：
        from scoring.report import ReportGenerator
        gen = ReportGenerator()
        html_path = gen.generate(report, output_dir="./reports")
        print(f"报告：{html_path}")
    """

    def __init__(self, config: "ScoringConfig | None" = None) -> None:
        self._config = config

    def generate(self, report: "ScoreReport", output_dir: str) -> str:
        """
        生成 HTML 报告，写入 output_dir/report_{session_id}.html。

        返回：HTML 文件绝对路径
        """
        os.makedirs(output_dir, exist_ok=True)
        html = _render_html(report)
        fname = f"report_{report.session_id}_{report.robot_id}.html"
        out_path = os.path.join(output_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html)
        return str(Path(out_path).resolve())


# ─────────────────────────────────────────────────────────────────
# HTML 渲染
# ─────────────────────────────────────────────────────────────────

def _render_html(report: "ScoreReport") -> str:
    grade_color = _GRADE_COLOR.get(report.grade, "#9ca3af")
    overall_color = _status_color_by_score(report.overall_score)
    modality_rows = "".join(
        f"<tr><td>{mod}</td><td>{cnt} 个文件</td></tr>"
        for mod, cnt in sorted(report.data_summary.get("modalities", {}).items())
    )
    duration = report.data_summary.get("duration_sec", 0)
    total_files = report.data_summary.get("total_files", 0)
    time_start  = report.data_summary.get("time_start_iso", "-")
    time_end    = report.data_summary.get("time_end_iso",   "-")

    # 雷达图数据
    radar_labels  = [f'"{m.display_name}"' for m in report.metrics if not m.is_skip]
    radar_scores  = [max(0, m.score) for m in report.metrics if not m.is_skip]
    radar_colors  = [f'"{_status_color_by_score(s)}"' for s in radar_scores]

    # 各模块详情面板（脱敏检查用专用渲染）
    metric_panels = "\n".join(
        _render_desensitize_panel(m, i) if m.name == "desensitize_check"
        else _render_metric_panel(m, i)
        for i, m in enumerate(report.metrics)
    )

    # 建议列表
    rec_html = "".join(f"<li>{r}</li>" for r in report.recommendations) or "<li>暂无建议</li>"

    # 场景概览卡片
    scene_html = _render_scene_card(report.scene_context)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{report.data_summary.get('scoring', {}).get('report_title', '机器人数据质量报告')} — {report.session_id}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
:root {{
  --bg: #0f172a; --surface: #1e293b; --surface2: #334155;
  --text: #f1f5f9; --text2: #94a3b8; --border: #475569;
  --accent: #6366f1; --radius: 12px;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif;
       font-size: 14px; line-height: 1.6; padding: 24px; }}
.container {{ max-width: 1200px; margin: 0 auto; }}

/* Header */
.header {{ background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
           border-radius: var(--radius); padding: 32px; margin-bottom: 24px; }}
.header h1 {{ font-size: 26px; font-weight: 700; margin-bottom: 8px; }}
.header .meta {{ color: rgba(255,255,255,0.8); font-size: 13px; }}
.header .meta span {{ margin-right: 20px; }}

/* Score Hero */
.score-hero {{ display: grid; grid-template-columns: auto 1fr; gap: 24px;
               align-items: center; background: var(--surface);
               border-radius: var(--radius); padding: 28px; margin-bottom: 24px; }}
.big-score {{ text-align: center; }}
.big-score .num {{ font-size: 72px; font-weight: 800; line-height: 1;
                   color: {overall_color}; }}
.big-score .label {{ color: var(--text2); font-size: 13px; margin-top: 4px; }}
.grade-badge {{ display: inline-block; background: {grade_color};
                color: #fff; font-size: 32px; font-weight: 800;
                width: 64px; height: 64px; border-radius: 50%;
                text-align: center; line-height: 64px; margin: 8px auto 0; }}
.score-info {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }}
.info-card {{ background: var(--surface2); border-radius: 8px; padding: 14px; }}
.info-card .v {{ font-size: 20px; font-weight: 700; color: var(--text); }}
.info-card .k {{ font-size: 12px; color: var(--text2); margin-top: 4px; }}

/* Metric Bar */
.metric-bars {{ background: var(--surface); border-radius: var(--radius);
                padding: 24px; margin-bottom: 24px; }}
.metric-bars h2 {{ font-size: 16px; font-weight: 600; margin-bottom: 16px; color: var(--text2); }}
.bar-row {{ display: flex; align-items: center; margin-bottom: 12px; gap: 12px; }}
.bar-label {{ width: 100px; font-size: 13px; color: var(--text); flex-shrink: 0; }}
.bar-track {{ flex: 1; height: 10px; background: var(--surface2); border-radius: 5px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 5px; transition: width .6s; }}
.bar-score {{ width: 44px; text-align: right; font-size: 13px; font-weight: 600; flex-shrink: 0; }}
.bar-status {{ width: 48px; text-align: center; font-size: 11px; border-radius: 4px;
               padding: 1px 6px; flex-shrink: 0; }}

/* Radar + Bars layout */
.overview-grid {{ display: grid; grid-template-columns: 360px 1fr; gap: 24px;
                  margin-bottom: 24px; }}
.chart-card {{ background: var(--surface); border-radius: var(--radius); padding: 24px; }}
.chart-card h2 {{ font-size: 16px; font-weight: 600; margin-bottom: 16px; color: var(--text2); }}

/* Metric Panel */
details {{ background: var(--surface); border-radius: var(--radius);
           margin-bottom: 16px; overflow: hidden; }}
summary {{ cursor: pointer; padding: 18px 24px; font-size: 15px; font-weight: 600;
           display: flex; align-items: center; gap: 12px; list-style: none;
           border-bottom: 1px solid transparent; }}
summary::-webkit-details-marker {{ display: none; }}
details[open] summary {{ border-bottom-color: var(--border); }}
summary .s-score {{ margin-left: auto; font-size: 18px; font-weight: 800; }}
summary .s-badge {{ font-size: 12px; padding: 2px 8px; border-radius: 4px; color: #fff; }}
.panel-body {{ padding: 24px; }}
.panel-body .summary-text {{ color: var(--text2); margin-bottom: 16px; }}

/* Frame chart */
.frame-chart-wrap {{ margin: 16px 0; height: 180px; }}

/* Thumbnails */
.thumb-section {{ margin-top: 16px; }}
.thumb-section h4 {{ font-size: 13px; color: var(--text2); margin-bottom: 10px; }}
.thumb-row {{ display: flex; gap: 10px; flex-wrap: wrap; }}
.thumb-item {{ text-align: center; }}
.thumb-item img {{ border-radius: 6px; border: 2px solid var(--border);
                   display: block; width: 160px; height: 90px; object-fit: cover; }}
.thumb-item .t-score {{ font-size: 12px; margin-top: 4px; }}
.thumb-item .t-ts {{ font-size: 11px; color: var(--text2); }}

/* Details table */
.detail-table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }}
.detail-table td {{ padding: 6px 10px; border-bottom: 1px solid var(--border); }}
.detail-table td:first-child {{ color: var(--text2); width: 45%; }}

/* Issues */
.issue-list {{ margin: 12px 0; }}
.issue-item {{ background: rgba(239,68,68,.12); border-left: 3px solid #ef4444;
               padding: 8px 12px; border-radius: 0 6px 6px 0; margin-bottom: 6px;
               font-size: 13px; }}

/* Recommendations */
.rec-section {{ background: var(--surface); border-radius: var(--radius);
                padding: 24px; margin-bottom: 24px; }}
.rec-section h2 {{ font-size: 16px; font-weight: 600; margin-bottom: 12px; }}
.rec-section .summary-p {{ color: var(--text2); margin-bottom: 16px; }}
.rec-section ul {{ padding-left: 20px; }}
.rec-section li {{ margin-bottom: 8px; color: var(--text); }}

/* Footer */
.footer {{ text-align: center; color: var(--text2); font-size: 12px; margin-top: 40px; }}

/* Data table */
.data-summary {{ background: var(--surface); border-radius: var(--radius);
                 padding: 20px 24px; margin-bottom: 24px; }}
.data-summary h2 {{ font-size: 14px; font-weight: 600; color: var(--text2); margin-bottom: 12px; }}
.modality-table {{ font-size: 13px; width: 100%; }}
.modality-table td {{ padding: 4px 8px; }}
.modality-table td:first-child {{ color: var(--accent); font-family: monospace; }}

/* Desensitize comparison */
.desen-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 16px; margin-top: 16px; }}
.desen-pair {{ background: var(--surface2); border-radius: 8px; overflow: hidden; }}
.desen-pair .dp-header {{ padding: 8px 12px; font-size: 12px; color: var(--text2);
                          display: flex; justify-content: space-between; }}
.desen-imgs {{ display: grid; grid-template-columns: 1fr 1fr; }}
.desen-imgs img {{ width: 100%; display: block; }}
.desen-label {{ text-align: center; font-size: 11px; padding: 4px;
                background: var(--surface); color: var(--text2); }}
.scene-card {{ background: var(--surface); border-radius: var(--radius);
               padding: 20px 24px; margin-bottom: 24px;
               border-left: 4px solid var(--accent); }}
.scene-card h2 {{ font-size: 14px; font-weight: 600; color: var(--text2); margin-bottom: 14px; }}
.scene-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 12px;
               margin-bottom: 14px; }}
.scene-tag {{ background: var(--surface2); border-radius: 8px; padding: 10px 14px; }}
.scene-tag .s-key {{ font-size: 11px; color: var(--text2); margin-bottom: 3px; }}
.scene-tag .s-val {{ font-size: 13px; font-weight: 600; color: var(--text); }}
.scene-desc {{ font-size: 13px; color: var(--text2); line-height: 1.7; }}
.scene-mode {{ font-size: 11px; color: var(--text2); margin-top: 10px; }}
.scene-objects {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0; }}
.scene-obj-tag {{ background: var(--surface2); border: 1px solid var(--border);
                  border-radius: 4px; padding: 2px 8px; font-size: 12px; color: var(--text); }}
</style>
</head>
<body>
<div class="container">

<!-- Header -->
<div class="header">
  <h1>机器人数据质量报告</h1>
  <div class="meta">
    <span>Session: <b>{report.session_id}</b></span>
    <span>Robot: <b>{report.robot_id}</b></span>
    <span>生成时间: {report.generated_at}</span>
  </div>
</div>

<!-- Score Hero -->
<div class="score-hero">
  <div class="big-score">
    <div class="num">{report.overall_score:.1f}</div>
    <div class="label">综合评分</div>
    <div class="grade-badge">{report.grade}</div>
  </div>
  <div class="score-info">
    <div class="info-card"><div class="v">{total_files}</div><div class="k">总文件数</div></div>
    <div class="info-card"><div class="v">{len(report.data_summary.get('modalities',{}))}</div><div class="k">数据模态数</div></div>
    <div class="info-card"><div class="v">{duration}s</div><div class="k">数据时长</div></div>
    <div class="info-card"><div class="v">{len(report.scored_metrics)}/{len(report.metrics)}</div><div class="k">有效评分维度</div></div>
    <div class="info-card"><div class="v" style="font-size:13px">{time_start[:19] if time_start != '-' else '-'}</div><div class="k">数据开始时间</div></div>
    <div class="info-card"><div class="v" style="font-size:13px">{time_end[:19] if time_end != '-' else '-'}</div><div class="k">数据结束时间</div></div>
  </div>
</div>

<!-- Overview: Radar + Bars -->
<div class="overview-grid">
  <div class="chart-card">
    <h2>综合雷达图</h2>
    <canvas id="radarChart" height="300"></canvas>
  </div>
  <div class="chart-card">
    <h2>各维度评分</h2>
    {_render_metric_bars(report.metrics)}
  </div>
</div>

<!-- Scene Context -->
{scene_html}

<!-- Data Summary -->
<div class="data-summary">
  <h2>数据模态分布</h2>
  <table class="modality-table"><tbody>{modality_rows}</tbody></table>
</div>

<!-- Metric Panels -->
{metric_panels}

<!-- Recommendations -->
<div class="rec-section">
  <h2>综合评估与建议</h2>
  <p class="summary-p">{report.final_summary}</p>
  <ul>{rec_html}</ul>
</div>

<div class="footer">
  由 scoring.report.ReportGenerator 生成 · {report.generated_at}
</div>

</div><!-- /container -->

<script>
// 雷达图
const rLabels = [{', '.join(radar_labels)}];
const rScores = {json.dumps(radar_scores)};
const rColors = [{', '.join(radar_colors)}];
new Chart(document.getElementById('radarChart'), {{
  type: 'radar',
  data: {{
    labels: rLabels,
    datasets: [{{
      label: '评分',
      data: rScores,
      backgroundColor: 'rgba(99,102,241,0.2)',
      borderColor: '#6366f1',
      pointBackgroundColor: rColors,
      pointRadius: 5,
    }}]
  }},
  options: {{
    scales: {{ r: {{
      min: 0, max: 100,
      ticks: {{ color: '#94a3b8', stepSize: 20 }},
      grid: {{ color: '#334155' }},
      pointLabels: {{ color: '#f1f5f9', font: {{ size: 12 }} }}
    }} }},
    plugins: {{ legend: {{ display: false }} }}
  }}
}});

// 帧级折线图（按 metric）
{_render_frame_chart_js(report.metrics)}
</script>
</body>
</html>"""


def _status_color_by_score(score: float) -> str:
    if score >= 75:
        return _STATUS_COLOR["good"]
    if score >= 50:
        return _STATUS_COLOR["warning"]
    return _STATUS_COLOR["bad"]


def _render_metric_bars(metrics: "list[MetricResult]") -> str:
    rows = []
    for m in metrics:
        color = _STATUS_COLOR.get(m.status, "#9ca3af")
        score_str = f"{m.score:.1f}" if m.score >= 0 else "—"
        pct = max(0, m.score) if m.score >= 0 else 0
        badge_style = f"background:{color}"
        rows.append(f"""
        <div class="bar-row">
          <div class="bar-label">{m.display_name}</div>
          <div class="bar-track"><div class="bar-fill" style="width:{pct}%;background:{color}"></div></div>
          <div class="bar-score" style="color:{color}">{score_str}</div>
          <div class="bar-status" style="{badge_style};color:#fff">{_STATUS_LABEL.get(m.status,'')}</div>
        </div>""")
    return "\n".join(rows)


def _render_metric_panel(m: "MetricResult", idx: int) -> str:
    color  = _STATUS_COLOR.get(m.status, "#9ca3af")
    score_str = f"{m.score:.1f}" if m.score >= 0 else "跳过"

    # 详情表格
    detail_rows = "".join(
        f"<tr><td>{k}</td><td>{_fmt_val(v)}</td></tr>"
        for k, v in m.details.items()
        if not isinstance(v, (list, dict)) or len(str(v)) < 100
    )
    detail_html = f'<table class="detail-table"><tbody>{detail_rows}</tbody></table>' if detail_rows else ""

    # 问题列表
    issues_html = ""
    if m.issues:
        items = "".join(f'<div class="issue-item">{i}</div>' for i in m.issues)
        issues_html = f'<div class="issue-list"><b>发现的问题：</b>{items}</div>'

    # 帧级图表（如有）
    chart_html = ""
    if m.frame_scores and not m.is_skip:
        chart_html = f'<div class="frame-chart-wrap"><canvas id="chart_{m.name}_{idx}"></canvas></div>'

    # 最高/最低帧缩略图
    thumb_html = _render_thumbnails(m)

    return f"""
<details>
  <summary>
    <span class="s-badge" style="background:{color}">{_STATUS_LABEL.get(m.status,'')}</span>
    {m.display_name}
    <span class="s-score" style="color:{color}">{score_str}</span>
  </summary>
  <div class="panel-body">
    <p class="summary-text">{m.summary}</p>
    {detail_html}
    {issues_html}
    {chart_html}
    {thumb_html}
  </div>
</details>"""


def _render_thumbnails(m: "MetricResult") -> str:
    best   = [f for f in m.best_frames[:3]  if f.thumbnail_b64]
    worst  = [f for f in m.worst_frames[:3] if f.thumbnail_b64]
    if not best and not worst:
        return ""
    html_parts = []
    if best:
        items = "".join(
            f'<div class="thumb-item">'
            f'<img src="data:image/jpeg;base64,{f.thumbnail_b64}" alt="帧{f.frame_index}">'
            f'<div class="t-score" style="color:#22c55e">{f.score:.1f}分</div>'
            f'<div class="t-ts">帧 #{f.frame_index}</div>'
            f'</div>'
            for f in best
        )
        html_parts.append(f'<div class="thumb-section"><h4>评分最高帧</h4><div class="thumb-row">{items}</div></div>')
    if worst:
        items = "".join(
            f'<div class="thumb-item">'
            f'<img src="data:image/jpeg;base64,{f.thumbnail_b64}" alt="帧{f.frame_index}">'
            f'<div class="t-score" style="color:#ef4444">{f.score:.1f}分</div>'
            f'<div class="t-ts">帧 #{f.frame_index}</div>'
            f'</div>'
            for f in worst
        )
        html_parts.append(f'<div class="thumb-section"><h4>评分最低帧</h4><div class="thumb-row">{items}</div></div>')
    return "\n".join(html_parts)


def _render_frame_chart_js(metrics: "list[MetricResult]") -> str:
    scripts = []
    for idx, m in enumerate(metrics):
        if not m.frame_scores or m.is_skip:
            continue
        canvas_id = f"chart_{m.name}_{idx}"
        # 最多取 300 个点
        fscores = m.frame_scores
        step = max(1, len(fscores) // 300)
        sampled = fscores[::step]
        labels = [str(f.timestamp_ms) for f in sampled]
        scores = [max(0, f.score) for f in sampled]
        color  = _STATUS_COLOR.get(m.status, "#6366f1")
        scripts.append(f"""
(function() {{
  var el = document.getElementById('{canvas_id}');
  if (!el) return;
  new Chart(el, {{
    type: 'line',
    data: {{
      labels: {json.dumps(labels)},
      datasets: [{{
        label: '{m.display_name}评分',
        data: {json.dumps(scores)},
        borderColor: '{color}',
        backgroundColor: '{color}22',
        borderWidth: 1.5,
        pointRadius: 0,
        tension: 0.3,
        fill: true,
      }}]
    }},
    options: {{
      animation: false,
      scales: {{
        x: {{ display: false }},
        y: {{ min: 0, max: 100,
              grid: {{ color: '#334155' }},
              ticks: {{ color: '#94a3b8', stepSize: 25 }} }}
      }},
      plugins: {{
        legend: {{ display: false }},
        tooltip: {{ callbacks: {{
          title: function(items) {{ return 't=' + items[0].label + 'ms'; }},
        }} }}
      }}
    }}
  }});
}})();""")
    return "\n".join(scripts)


def _fmt_val(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, list):
        return ", ".join(str(x) for x in v[:5]) + ("..." if len(v) > 5 else "")
    return str(v)


def _render_scene_card(scene_ctx) -> str:
    """渲染场景概览卡片（scene_ctx 为 SceneContext 或 None）"""
    if scene_ctx is None:
        return ""

    # 跳过分析失败且没有任何有用信息的情况
    if scene_ctx.mode == "skip" and not scene_ctx.description:
        return ""

    # 标签行
    tags = [
        ("场景类型", scene_ctx.scene_type),
        ("主要活动", scene_ctx.activity_type),
        ("摄像头视角", scene_ctx.camera_view),
        ("光照条件", scene_ctx.lighting),
    ]
    tags_html = "".join(
        f'<div class="scene-tag"><div class="s-key">{k}</div><div class="s-val">{v}</div></div>'
        for k, v in tags
        if v and v not in ("未知", "未分析", "")
    )

    # 关键物体标签
    objects_html = ""
    if scene_ctx.key_objects:
        chips = "".join(f'<span class="scene-obj-tag">{o}</span>' for o in scene_ctx.key_objects)
        objects_html = f'<div class="scene-tag"><div class="s-key">关键物体</div></div><div class="scene-objects">{chips}</div>'

    # 质量观察
    obs_html = f'<p class="scene-desc">{scene_ctx.quality_observations}</p>' if scene_ctx.quality_observations else ""

    # 综合描述
    desc_html = f'<p class="scene-desc">{scene_ctx.description}</p>' if scene_ctx.description else ""

    # 错误/降级提示
    err_note = f'<div class="scene-mode">⚠ {scene_ctx.error}</div>' if scene_ctx.error else ""

    # 分析模式标注
    mode_map = {"claude": "Claude Vision API", "yolo": "YOLO 本地推理", "skip": "跳过", "": ""}
    mode_label = mode_map.get(scene_ctx.mode, scene_ctx.mode)
    mode_html = (
        f'<div class="scene-mode">分析模式: {mode_label}'
        + (f' ({scene_ctx.model_used})' if scene_ctx.model_used else '')
        + f' · 分析帧数: {scene_ctx.frames_analyzed}</div>'
        if scene_ctx.frames_analyzed > 0 else ""
    )

    return f"""
<div class="scene-card">
  <h2>场景概览</h2>
  <div class="scene-grid">{tags_html}</div>
  {objects_html}
  {obs_html}
  {desc_html}
  {err_note}
  {mode_html}
</div>"""


def _render_desensitize_panel(m: "MetricResult", idx: int) -> str:
    """渲染脱敏检查折叠面板（含原图/打码对比）"""
    color = _STATUS_COLOR.get(m.status, "#9ca3af")
    label = _STATUS_LABEL.get(m.status, "")

    if m.is_skip:
        return f"""
<details>
  <summary>
    <span class="s-badge" style="background:{color}">{label}</span>
    {m.display_name}
    <span class="s-score" style="color:{color}">--</span>
  </summary>
  <div class="panel-body"><p class="summary-text">{m.summary}</p></div>
</details>"""

    samples = m.details.get("samples", [])
    det_rate = m.details.get("detection_rate", 0)
    backend  = m.details.get("detector_backend", "")
    sampled  = m.details.get("sampled_frames", 0)
    detected = m.details.get("detected_frames", 0)
    total_det = m.details.get("total_detections", 0)

    # 对比卡片
    pair_cards = ""
    for s in samples:
        frame_label = f"帧 #{s['frame_index']}  {s['timestamp_ms']}ms"
        det_tag = (
            f'<span style="color:#f59e0b">检测到 {s["detections"]} 处 ({", ".join(s["labels"])})</span>'
            if s["detections"] > 0
            else '<span style="color:#22c55e">未检测到敏感目标</span>'
        )
        pair_cards += f"""
<div class="desen-pair">
  <div class="dp-header"><span>{frame_label}</span>{det_tag}</div>
  <div class="desen-imgs">
    <div>
      <img src="data:image/jpeg;base64,{s['original_b64']}" alt="原图">
      <div class="desen-label">原图</div>
    </div>
    <div>
      <img src="data:image/jpeg;base64,{s['masked_b64']}" alt="打码后">
      <div class="desen-label">打码后</div>
    </div>
  </div>
</div>"""

    status_text = (
        f"共采样 {sampled} 帧，{detected} 帧含敏感目标，共 {total_det} 处检测结果"
        if det_rate > 0 else
        f"共采样 {sampled} 帧，均未检测到敏感目标（人脸/人体）"
    )

    issues_html = ""
    if m.issues:
        items = "".join(f'<div class="issue-item">{i}</div>' for i in m.issues)
        issues_html = f'<div class="issue-list">{items}</div>'

    return f"""
<details>
  <summary>
    <span class="s-badge" style="background:{color}">{label}</span>
    {m.display_name}
    <span class="s-score" style="color:{color};font-size:14px">{status_text[:30]}...</span>
  </summary>
  <div class="panel-body">
    <p class="summary-text">{m.summary}</p>
    <p class="summary-text" style="font-size:12px;margin-top:4px">检测后端：{backend}</p>
    {issues_html}
    <div class="desen-grid">{pair_cards}</div>
  </div>
</details>"""
