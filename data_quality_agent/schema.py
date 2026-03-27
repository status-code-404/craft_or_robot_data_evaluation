"""
数据质量报告 JSON Schema 定义
使用 Pydantic 确保严格类型约束和序列化
"""
from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field
import uuid
from datetime import datetime


class TimeSegment(BaseModel):
    start_sec: float = Field(..., description="片段开始时间（秒）")
    end_sec: float = Field(..., description="片段结束时间（秒）")
    confidence: float = Field(..., ge=0.0, le=1.0, description="置信度 [0,1]")


class FaceDetectionResult(BaseModel):
    detected: bool
    count: int = Field(0, description="检测到的人脸数量（跨帧去重估算）")
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    timestamps: List[TimeSegment] = Field(default_factory=list, description="出现时间段")


class VoiceDetectionResult(BaseModel):
    detected: bool
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    segments: List[TimeSegment] = Field(default_factory=list, description="人声时间段")
    duration_seconds: float = Field(0.0, description="人声总时长（秒）")


class GaitDetectionResult(BaseModel):
    detected: bool
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    note: str = Field(
        "基于姿态估计的步态检测，实验性功能，误报率较高",
        description="说明"
    )
    timestamps: List[TimeSegment] = Field(default_factory=list)


class SensitiveInfoResult(BaseModel):
    contains_sensitive: bool = Field(..., description="是否包含任何敏感信息")
    human_face: FaceDetectionResult
    human_voice: VoiceDetectionResult
    human_gait: GaitDetectionResult


class VideoQualityResult(BaseModel):
    clarity_score: float = Field(..., ge=0.0, le=100.0, description="清晰度评分 [0,100]")
    motion_continuity_score: float = Field(..., ge=0.0, le=100.0, description="动作连贯性评分 [0,100]")
    resolution: str = Field(..., description="视频分辨率，如 '1920x1080'")
    fps: float = Field(..., description="帧率")
    duration_seconds: float
    total_frames: int
    blurry_frame_ratio: float = Field(..., ge=0.0, le=1.0, description="模糊帧占比")
    motion_anomaly_count: int = Field(0, description="运动异常帧数（光流突变）")


class SensorQualityResult(BaseModel):
    completeness_score: float = Field(..., ge=0.0, le=100.0, description="数据完整性评分")
    anomaly_count: int = Field(0, description="异常值数量")
    data_gaps: List[dict] = Field(default_factory=list, description="数据缺失时间段")
    channels_analyzed: List[str] = Field(default_factory=list, description="分析的传感器通道")
    sample_rate_hz: Optional[float] = None


class QualityIssue(BaseModel):
    severity: str = Field(..., description="严重程度: critical / warning / info")
    category: str = Field(..., description="问题类别: video / sensor / sensitive")
    description: str


class QualityReport(BaseModel):
    """最终输出的质量报告（严格 JSON 格式）"""
    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    data_source: dict = Field(..., description="输入文件信息")

    video_quality: VideoQualityResult
    sensor_quality: Optional[SensorQualityResult] = None
    sensitive_info: SensitiveInfoResult

    overall_quality_score: float = Field(..., ge=0.0, le=100.0, description="综合质量评分")
    pass_quality_check: bool = Field(..., description="是否通过质量检查")
    issues: List[QualityIssue] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    agent_reasoning_summary: str = Field(..., description="Agent 推理摘要")
