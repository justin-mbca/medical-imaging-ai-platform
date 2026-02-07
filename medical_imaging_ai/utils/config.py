"""
Configuration management for the medical imaging AI platform.

Supports environment-based configuration with defaults for development,
testing, and production environments.
"""

import os
from dataclasses import dataclass, asdict
from typing import Optional
from enum import Enum


class Environment(str, Enum):
    """Supported deployment environments."""
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class ModelType(str, Enum):
    """Supported model types."""
    CLASSIFICATION = "classification"
    SEGMENTATION = "segmentation"
    DETECTION = "detection"


@dataclass
class MLflowConfig:
    """MLflow configuration for experiment tracking."""
    tracking_uri: str = "http://localhost:5000"
    artifact_root: str = "./mlruns"
    experiment_name: str = "medical_imaging_experiments"
    tags: dict = None

    def __post_init__(self):
        if self.tags is None:
            self.tags = {}


@dataclass
class DicomConfig:
    """DICOM processing configuration."""
    max_image_size: tuple = (512, 512)
    normalization_method: str = "standardization"  # "standardization" or "minmax"
    bit_depth: int = 16
    anonymize: bool = True


@dataclass
class ModelConfig:
    """Model configuration."""
    model_name: str
    model_version: str
    model_type: ModelType
    input_shape: tuple = (3, 224, 224)  # DICOM channel, height, width
    num_classes: int = 2  # Binary classification
    checkpoint_path: Optional[str] = None
    enable_gradient_checkpointing: bool = False


@dataclass
class PipelineConfig:
    """Inference pipeline configuration."""
    batch_size: int = 1
    device: str = "cpu"  # "cpu" or "cuda"
    enable_audit_logging: bool = True
    max_inference_time_seconds: float = 30.0
    enable_ood_detection: bool = True


@dataclass
class RAGConfig:
    """RAG and explainability configuration."""
    enable_rag: bool = True
    llm_provider: str = "openai"  # "openai", "anthropic", etc.
    llm_model: str = "gpt-4"
    temperature: float = 0.2
    max_tokens: int = 1024
    retrieval_top_k: int = 5
    guidelines_path: str = "./data/guidelines"


@dataclass
class AuditConfig:
    """Audit and compliance logging configuration."""
    log_level: str = "INFO"
    audit_log_path: str = "./logs/audit.log"
    store_inputs: bool = False  # Set to True only with explicit consent
    store_outputs: bool = True
    retention_days: int = 90


@dataclass
class PlatformConfig:
    """Top-level platform configuration."""
    environment: Environment = Environment.DEVELOPMENT
    mlflow: MLflowConfig = None
    dicom: DicomConfig = None
    model: ModelConfig = None
    pipeline: PipelineConfig = None
    rag: RAGConfig = None
    audit: AuditConfig = None

    def __post_init__(self):
        if self.mlflow is None:
            self.mlflow = MLflowConfig()
        if self.dicom is None:
            self.dicom = DicomConfig()
        if self.pipeline is None:
            self.pipeline = PipelineConfig()
        if self.rag is None:
            self.rag = RAGConfig()
        if self.audit is None:
            self.audit = AuditConfig()

    @classmethod
    def from_env(cls) -> "PlatformConfig":
        """Load configuration from environment variables."""
        env = Environment(os.getenv("ENVIRONMENT", "development"))

        # Environment-specific defaults
        if env == Environment.PRODUCTION:
            device = "cuda"
            log_level = "WARNING"
            enable_ood = True
        elif env == Environment.TESTING:
            device = "cpu"
            log_level = "DEBUG"
            enable_ood = False
        else:  # DEVELOPMENT
            device = "cpu"
            log_level = "INFO"
            enable_ood = True

        pipeline_cfg = PipelineConfig(
            device=device,
            enable_ood_detection=enable_ood,
            batch_size=int(os.getenv("BATCH_SIZE", "1")),
        )

        audit_cfg = AuditConfig(
            log_level=log_level,
            audit_log_path=os.getenv("AUDIT_LOG_PATH", "./logs/audit.log"),
        )

        return cls(
            environment=env,
            pipeline=pipeline_cfg,
            audit=audit_cfg,
        )

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return asdict(self)
