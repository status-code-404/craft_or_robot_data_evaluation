"""
人声检测工具
使用 silero-vad（轻量、准确、本地推理，无需云服务）
备选: webrtcvad（更轻量，但对音质要求更高）

安装: pip install silero-vad soundfile torch
"""
import json
import soundfile as sf
import numpy as np
from typing import List


def _extract_audio_from_video(video_path: str, out_wav: str = "/tmp/audio_tmp.wav") -> str:
    """用 ffmpeg 从视频中提取音频（16kHz 单声道，silero-vad 要求）"""
    import subprocess
    cmd = [
        "ffmpeg", "-i", video_path,
        "-ar", "16000",          # 16kHz
        "-ac", "1",              # 单声道
        "-y", out_wav,           # 覆盖输出
        "-loglevel", "error"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 提取音频失败: {result.stderr}")
    return out_wav


def _detect_with_silero(wav_path: str) -> dict:
    """使用 silero-vad 检测人声"""
    import torch
    from silero_vad import load_silero_vad, read_audio, get_speech_timestamps

    model = load_silero_vad()
    wav = read_audio(wav_path)  # 返回 16kHz tensor

    # 返回语音时间戳（单位：采样点）
    speech_timestamps = get_speech_timestamps(
        wav, model,
        threshold=0.5,            # 置信度阈值
        sampling_rate=16000,
        min_speech_duration_ms=250,  # 忽略短于 250ms 的片段
        min_silence_duration_ms=100,
    )

    sample_rate = 16000
    segments = []
    total_duration = 0.0

    for ts in speech_timestamps:
        start_sec = ts["start"] / sample_rate
        end_sec = ts["end"] / sample_rate
        duration = end_sec - start_sec
        total_duration += duration
        segments.append({
            "start_sec": round(start_sec, 2),
            "end_sec": round(end_sec, 2),
            "confidence": 0.90  # silero 整体置信度较高
        })

    detected = len(segments) > 0
    confidence = 0.90 if detected else 0.0

    return {
        "detected": detected,
        "confidence": confidence,
        "segments": segments,
        "duration_seconds": round(total_duration, 2)
    }


def _detect_with_webrtcvad(wav_path: str, aggressiveness: int = 2) -> dict:
    """
    webrtcvad fallback（不依赖 torch，更轻量）
    aggressiveness: 0-3，越大越激进（更多检测为语音）
    """
    import webrtcvad
    import struct

    vad = webrtcvad.Vad(aggressiveness)
    audio, sample_rate = sf.read(wav_path, dtype="int16")

    # webrtcvad 要求 8/16/32kHz，帧长 10/20/30ms
    frame_duration_ms = 30
    frame_size = int(sample_rate * frame_duration_ms / 1000)

    segments = []
    in_speech = False
    seg_start = 0.0
    total_duration = 0.0

    for i in range(0, len(audio) - frame_size, frame_size):
        frame = audio[i: i + frame_size]
        if len(frame) < frame_size:
            break
        # 转为 bytes
        frame_bytes = struct.pack(f"{len(frame)}h", *frame)
        is_speech = vad.is_speech(frame_bytes, sample_rate)
        current_time = i / sample_rate

        if is_speech and not in_speech:
            in_speech = True
            seg_start = current_time
        elif not is_speech and in_speech:
            end_time = current_time
            duration = end_time - seg_start
            if duration > 0.25:  # 忽略过短片段
                segments.append({
                    "start_sec": round(seg_start, 2),
                    "end_sec": round(end_time, 2),
                    "confidence": 0.70
                })
                total_duration += duration
            in_speech = False

    detected = len(segments) > 0
    return {
        "detected": detected,
        "confidence": 0.70 if detected else 0.0,
        "segments": segments,
        "duration_seconds": round(total_duration, 2)
    }


def detect_voice_in_video(video_path: str) -> dict:
    """主入口：自动选择最佳可用后端"""
    wav_path = _extract_audio_from_video(video_path)

    # 优先使用 silero-vad（精度更高）
    try:
        import silero_vad  # noqa
        return _detect_with_silero(wav_path)
    except ImportError:
        pass

    # fallback 到 webrtcvad
    try:
        import webrtcvad  # noqa
        return _detect_with_webrtcvad(wav_path)
    except ImportError:
        return {
            "detected": False,
            "confidence": 0.0,
            "segments": [],
            "duration_seconds": 0.0,
            "note": "未安装人声检测库（silero-vad 或 webrtcvad），跳过检测"
        }


def tool_detect_voice(video_path: str) -> str:
    try:
        return json.dumps(detect_voice_in_video(video_path), ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})
