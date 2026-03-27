"""
数据质量评估 Agent 主入口

使用 Claude claude-opus-4-6 作为推理核心，通过工具调用协调各检测模块，
最终输出严格 JSON 格式的质量报告。

用法:
    python main.py --video /path/to/video.mp4 --sensor /path/to/sensor.csv
    python main.py --video /path/to/video.mp4  # 仅视频
"""
import argparse
import json
import os
import sys
from anthropic import beta_tool, Anthropic
from schema import QualityReport

# 导入工具函数
from tools.video_clarity import tool_analyze_video
from tools.face_detector import tool_detect_faces
from tools.voice_detector import tool_detect_voice
from tools.gait_detector import tool_detect_gait
from tools.sensor_analyzer import tool_analyze_sensor


# ─────────────────────────────────────────────────────────────────────────────
# Tool 定义（使用 @beta_tool 装饰器，SDK 自动生成 JSON Schema）
# ─────────────────────────────────────────────────────────────────────────────

@beta_tool
def analyze_video_quality(video_path: str) -> str:
    """
    分析视频的清晰度（拉普拉斯方差）和动作连贯性（光流分析）。
    返回清晰度评分、连贯性评分、分辨率、帧率、时长等指标。

    Args:
        video_path: 视频文件的绝对路径
    """
    return tool_analyze_video(video_path)


@beta_tool
def detect_human_face(video_path: str) -> str:
    """
    检测视频中是否存在人脸，返回检测到人脸的时间段和置信度。
    使用 DNN 人脸检测模型（OpenCV SSD ResNet），Haar Cascade 作为备选。

    Args:
        video_path: 视频文件的绝对路径
    """
    return tool_detect_faces(video_path)


@beta_tool
def detect_human_voice(video_path: str) -> str:
    """
    检测视频音轨中是否包含人类声音（语音活动检测）。
    使用 silero-vad 或 webrtcvad 进行检测，返回人声时间段和总时长。

    Args:
        video_path: 视频文件的绝对路径
    """
    return tool_detect_voice(video_path)


@beta_tool
def detect_human_gait(video_path: str) -> str:
    """
    实验性功能：检测视频中是否存在可识别的人类步态（行走模式）。
    基于 MediaPipe Pose 姿态估计 + 踝关节运动周期性分析。
    注意：此功能误报率较高，建议将置信度 < 0.6 的结果标记为可疑而非确认。

    Args:
        video_path: 视频文件的绝对路径
    """
    return tool_detect_gait(video_path)


@beta_tool
def analyze_sensor_quality(sensor_data_path: str) -> str:
    """
    分析传感器数据质量，包括完整性、异常值、数据缺口、采样率稳定性。
    支持 CSV（含 timestamp 列）和 JSON 格式。

    Args:
        sensor_data_path: 传感器数据文件路径（.csv 或 .json）
    """
    return tool_analyze_sensor(sensor_data_path)


# ─────────────────────────────────────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────────────────────────────────────

def build_system_prompt(video_path: str, sensor_path: str | None) -> str:
    inputs_desc = f"视频文件: {video_path}"
    if sensor_path:
        inputs_desc += f"\n传感器数据: {sensor_path}"

    return f"""你是一个专业的机器人采集数据质量评估 Agent。

## 你的任务
分析以下输入数据，生成一份严格 JSON 格式的质量报告：
{inputs_desc}

## 分析步骤（必须按此顺序执行所有工具调用）
1. 调用 `analyze_video_quality` 分析视频清晰度和连贯性
2. 调用 `detect_human_face` 检测人脸
3. 调用 `detect_human_voice` 检测人声
4. 调用 `detect_human_gait` 检测步态（实验性）
{f'5. 调用 `analyze_sensor_quality` 分析传感器数据' if sensor_path else ''}

## 综合评分规则
- overall_quality_score = video_clarity * 0.3 + motion_continuity * 0.3 + sensor_quality * 0.2 + sensitive_penalty * 0.2
- 敏感信息惩罚（sensitive_penalty）：
  * 无敏感信息 → 100分
  * 包含人脸（高置信度>0.8） → 扣40分
  * 包含人声 → 扣30分
  * 包含步态（置信度>0.6） → 扣20分
  * 多项叠加，最低0分
- pass_quality_check = overall_quality_score >= 60 AND NOT contains_sensitive(人脸高置信度 OR 人声)

## 输出要求
工具调用完成后，直接输出一个严格的 JSON 对象（不要有任何 markdown 代码块标记），
格式必须完全符合以下 schema：

{{
  "report_id": "uuid字符串",
  "timestamp": "ISO8601时间戳",
  "data_source": {{
    "video_path": "视频路径",
    "sensor_path": "传感器路径或null",
    "video_size_mb": 数字
  }},
  "video_quality": {{
    "clarity_score": 0-100,
    "motion_continuity_score": 0-100,
    "resolution": "宽x高",
    "fps": 数字,
    "duration_seconds": 数字,
    "total_frames": 整数,
    "blurry_frame_ratio": 0-1,
    "motion_anomaly_count": 整数
  }},
  "sensor_quality": null或{{
    "completeness_score": 0-100,
    "anomaly_count": 整数,
    "data_gaps": [],
    "channels_analyzed": [],
    "sample_rate_hz": 数字或null
  }},
  "sensitive_info": {{
    "contains_sensitive": true/false,
    "human_face": {{
      "detected": true/false,
      "count": 整数,
      "confidence": 0-1,
      "timestamps": [{{"start_sec": 数字, "end_sec": 数字, "confidence": 数字}}]
    }},
    "human_voice": {{
      "detected": true/false,
      "confidence": 0-1,
      "segments": [],
      "duration_seconds": 数字
    }},
    "human_gait": {{
      "detected": true/false,
      "confidence": 0-1,
      "note": "说明文字",
      "timestamps": []
    }}
  }},
  "overall_quality_score": 0-100,
  "pass_quality_check": true/false,
  "issues": [{{"severity": "critical/warning/info", "category": "video/sensor/sensitive", "description": "描述"}}],
  "recommendations": ["建议1", "建议2"],
  "agent_reasoning_summary": "你的推理摘要，说明评分依据"
}}
"""


# ─────────────────────────────────────────────────────────────────────────────
# Agent 主函数
# ─────────────────────────────────────────────────────────────────────────────

def run_quality_agent(video_path: str, sensor_path: str | None = None) -> QualityReport:
    """运行数据质量评估 Agent，返回验证过的 QualityReport 对象"""

    client = Anthropic()

    # 准备工具列表
    tools = [
        analyze_video_quality,
        detect_human_face,
        detect_human_voice,
        detect_human_gait,
    ]
    if sensor_path:
        tools.append(analyze_sensor_quality)

    # 初始消息
    messages = [{
        "role": "user",
        "content": (
            f"请对以下数据执行完整的质量评估分析：\n"
            f"视频: {video_path}\n"
            f"{'传感器数据: ' + sensor_path if sensor_path else '（无传感器数据）'}\n\n"
            "请按照系统提示中的步骤，调用所有相关工具，然后输出完整的 JSON 质量报告。"
        )
    }]

    print("🤖 启动数据质量评估 Agent...")
    print(f"   视频: {video_path}")
    if sensor_path:
        print(f"   传感器: {sensor_path}")
    print()

    # 使用 SDK 工具运行器（自动处理工具调用循环）
    runner = client.beta.messages.tool_runner(
        model="claude-opus-4-6",
        max_tokens=8192,
        thinking={"type": "adaptive"},   # 开启自适应思考
        system=build_system_prompt(video_path, sensor_path),
        tools=tools,
        messages=messages,
    )

    final_message = None
    for i, message in enumerate(runner):
        print(f"   [步骤 {i+1}] stop_reason={message.stop_reason}", end=" ")

        # 打印工具调用进度
        for block in message.content:
            if hasattr(block, "name"):
                print(f"→ 调用 {block.name}()", end=" ")
        print()

        final_message = message

    # 提取最终文本输出（JSON 报告）
    if final_message is None:
        raise RuntimeError("Agent 没有返回任何消息")

    json_text = None
    for block in final_message.content:
        if hasattr(block, "text") and block.type == "text":
            json_text = block.text.strip()
            break

    if not json_text:
        raise ValueError("Agent 未输出 JSON 报告")

    # 清理可能的 markdown 代码块包裹
    if json_text.startswith("```"):
        lines = json_text.split("\n")
        json_text = "\n".join(lines[1:-1])

    # 解析并验证
    raw_dict = json.loads(json_text)

    # 补充 data_source 字段
    if "data_source" not in raw_dict:
        raw_dict["data_source"] = {
            "video_path": video_path,
            "sensor_path": sensor_path,
            "video_size_mb": round(os.path.getsize(video_path) / 1024 / 1024, 2)
        }

    report = QualityReport(**raw_dict)
    return report


# ─────────────────────────────────────────────────────────────────────────────
# CLI 入口
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="机器人数据质量评估 Agent")
    parser.add_argument("--video", required=True, help="视频文件路径")
    parser.add_argument("--sensor", default=None, help="传感器数据文件路径（可选）")
    parser.add_argument("--output", default="quality_report.json", help="输出报告路径")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"错误：视频文件不存在: {args.video}", file=sys.stderr)
        sys.exit(1)

    if args.sensor and not os.path.exists(args.sensor):
        print(f"错误：传感器数据文件不存在: {args.sensor}", file=sys.stderr)
        sys.exit(1)

    try:
        report = run_quality_agent(args.video, args.sensor)

        # 输出 JSON 报告
        report_json = report.model_dump_json(indent=2, exclude_none=False)

        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report_json)

        print(f"\n✅ 质量报告已生成: {args.output}")
        print(f"   综合评分: {report.overall_quality_score:.1f}/100")
        print(f"   通过检查: {'✓' if report.pass_quality_check else '✗'}")
        print(f"   包含敏感信息: {'⚠️ 是' if report.sensitive_info.contains_sensitive else '否'}")

        if report.issues:
            print(f"\n⚠️  发现 {len(report.issues)} 个问题:")
            for issue in report.issues:
                icon = "🔴" if issue.severity == "critical" else "🟡"
                print(f"   {icon} [{issue.category}] {issue.description}")

    except json.JSONDecodeError as e:
        print(f"\n❌ JSON 解析失败: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Agent 运行失败: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
