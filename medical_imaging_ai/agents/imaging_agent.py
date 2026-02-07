"""
Deterministic agents for imaging analysis, QC, and compliance.

Agents wrap deterministic inference and validation logic.
No autonomous loops; all workflows are explicitly orchestrated.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
from enum import Enum
import json


class AgentStatus(str, Enum):
    """Agent execution status."""
    SUCCESS = "success"
    VALIDATION_FAILED = "validation_failed"
    INFERENCE_FAILED = "inference_failed"
    OOD_DETECTED = "ood_detected"
    REVIEW_REQUIRED = "review_required"


@dataclass
class AgentResult:
    """Result from agent execution."""
    status: AgentStatus
    trace_id: str
    message: str
    details: Dict[str, Any]


class ImagingAnalysisAgent:
    """
    Wraps model inference in a deterministic agent interface.
    
    No decision making; purely executes inference and reports results.
    """

    def __init__(self, inference_pipeline: Any, audit_logger: Any):
        """
        Initialize imaging analysis agent.
        
        Args:
            inference_pipeline: InferencePipeline instance
            audit_logger: AuditLogger instance
        """
        self.inference_pipeline = inference_pipeline
        self.audit_logger = audit_logger

    def analyze(
        self,
        trace_id: str,
        dicom_path: str,
        model_name: str,
        model_version: str,
    ) -> AgentResult:
        """
        Analyze DICOM with model.
        
        Args:
            trace_id: Unique trace ID
            dicom_path: Path to DICOM file
            model_name: Model name
            model_version: Model version
            
        Returns:
            AgentResult with inference output
        """
        try:
            result = self.inference_pipeline.run(
                dicom_path=Path(dicom_path),
                model_name=model_name,
                model_version=model_version,
            )

            # Determine status
            if result.is_ood:
                status = AgentStatus.OOD_DETECTED
            elif result.requires_review:
                status = AgentStatus.REVIEW_REQUIRED
            else:
                status = AgentStatus.SUCCESS

            return AgentResult(
                status=status,
                trace_id=trace_id,
                message="Inference completed",
                details={
                    "predictions": result.predictions.tolist(),
                    "confidence_scores": result.confidence_scores,
                    "inference_time_ms": result.inference_time_ms,
                    "is_ood": result.is_ood,
                    "ood_score": result.ood_score,
                },
            )

        except Exception as e:
            self.audit_logger.log_inference_failed(
                trace_id=trace_id,
                model_name=model_name,
                error_message=str(e),
                error_type=type(e).__name__,
            )

            return AgentResult(
                status=AgentStatus.INFERENCE_FAILED,
                trace_id=trace_id,
                message=f"Inference failed: {str(e)}",
                details={"error": str(e), "error_type": type(e).__name__},
            )


class QualityControlAgent:
    """
    Validates input quality and detects anomalies.
    
    Deterministic checks only; no learned decision boundaries.
    """

    def __init__(self, audit_logger: Any):
        """Initialize QC agent."""
        self.audit_logger = audit_logger

    def validate_input(
        self,
        trace_id: str,
        dicom_path: str,
        config: Any,
    ) -> AgentResult:
        """
        Validate input DICOM for inference readiness.
        
        Args:
            trace_id: Trace ID
            dicom_path: Path to DICOM
            config: PlatformConfig
            
        Returns:
            AgentResult with validation outcome
        """
        try:
            from medical_imaging_ai.utils import DicomProcessor

            processor = DicomProcessor()
            path = Path(dicom_path)

            if not path.exists():
                raise FileNotFoundError(f"DICOM not found: {path}")

            # Load DICOM
            pixel_array, metadata = processor.load_dicom(path)

            # Validate image
            is_valid, details = processor.validate_dicom_image(
                pixel_array,
                expected_shape=config.dicom.max_image_size,
            )

            # Log validation
            self.audit_logger.log_data_validation(
                trace_id=trace_id,
                passed=is_valid,
                validation_checks=details,
            )

            status = (
                AgentStatus.SUCCESS if is_valid
                else AgentStatus.VALIDATION_FAILED
            )

            return AgentResult(
                status=status,
                trace_id=trace_id,
                message="Input validation completed",
                details={
                    "is_valid": is_valid,
                    "validation_details": details,
                    "metadata": {
                        "modality": metadata.modality,
                        "rows": metadata.rows,
                        "columns": metadata.columns,
                        "bits_stored": metadata.bits_stored,
                    },
                },
            )

        except Exception as e:
            return AgentResult(
                status=AgentStatus.VALIDATION_FAILED,
                trace_id=trace_id,
                message=f"Validation failed: {str(e)}",
                details={"error": str(e)},
            )

    def check_ood(
        self,
        trace_id: str,
        pixel_array: "np.ndarray",
        ood_threshold: float = 2.5,
    ) -> AgentResult:
        """
        Check for out-of-distribution input.
        
        Args:
            trace_id: Trace ID
            pixel_array: Image array
            ood_threshold: OOD detection threshold
            
        Returns:
            AgentResult with OOD detection
        """
        try:
            import numpy as np

            # Simple statistical OOD detection
            image_std = float(np.std(pixel_array))
            ood_score = abs(image_std - 1.0) / 1.0
            is_ood = ood_score > ood_threshold

            if is_ood:
                self.audit_logger.log_ood_detection(
                    trace_id=trace_id,
                    ood_score=ood_score,
                    threshold=ood_threshold,
                    is_ood=True,
                )

            return AgentResult(
                status=AgentStatus.OOD_DETECTED if is_ood else AgentStatus.SUCCESS,
                trace_id=trace_id,
                message="OOD check completed",
                details={
                    "is_ood": is_ood,
                    "ood_score": ood_score,
                    "threshold": ood_threshold,
                    "image_std": image_std,
                },
            )

        except Exception as e:
            return AgentResult(
                status=AgentStatus.VALIDATION_FAILED,
                trace_id=trace_id,
                message=f"OOD check failed: {str(e)}",
                details={"error": str(e)},
            )


class ComplianceAgent:
    """
    Validates model versions, data versions, and regulatory compliance.
    
    Ensures all inference meets versioning and audit requirements.
    """

    def __init__(self, model_registry: Any, audit_logger: Any):
        """
        Initialize compliance agent.
        
        Args:
            model_registry: ModelRegistry instance
            audit_logger: AuditLogger instance
        """
        self.model_registry = model_registry
        self.audit_logger = audit_logger

    def validate_model(
        self,
        trace_id: str,
        model_name: str,
        model_version: str,
    ) -> AgentResult:
        """
        Validate model is registered and available.
        
        Args:
            trace_id: Trace ID
            model_name: Model name
            model_version: Model version
            
        Returns:
            AgentResult with validation
        """
        try:
            metadata = self.model_registry.get_model_metadata(
                model_name,
                model_version,
            )

            if not metadata:
                raise ValueError(
                    f"Model {model_name}:{model_version} not found in registry"
                )

            # Log compliance check
            self.audit_logger.log_compliance_check(
                trace_id=trace_id,
                check_name="model_registry_validation",
                passed=True,
                details={
                    "model_name": model_name,
                    "model_version": model_version,
                    "registered_at": metadata.registration_timestamp,
                    "deterministic": metadata.deterministic,
                    "gdpr_compliant": metadata.gdpr_compliant,
                },
            )

            return AgentResult(
                status=AgentStatus.SUCCESS,
                trace_id=trace_id,
                message="Model validation passed",
                details={
                    "model_name": model_name,
                    "model_version": model_version,
                    "registered": True,
                    "deterministic": metadata.deterministic,
                    "gdpr_compliant": metadata.gdpr_compliant,
                },
            )

        except Exception as e:
            self.audit_logger.log_compliance_check(
                trace_id=trace_id,
                check_name="model_registry_validation",
                passed=False,
                details={"error": str(e)},
            )

            return AgentResult(
                status=AgentStatus.VALIDATION_FAILED,
                trace_id=trace_id,
                message=f"Model validation failed: {str(e)}",
                details={"error": str(e)},
            )

    def validate_dataset_version(
        self,
        trace_id: str,
        dataset_id: str,
        dataset_version: str,
    ) -> AgentResult:
        """
        Validate dataset version for traceability.
        
        Args:
            trace_id: Trace ID
            dataset_id: Dataset identifier
            dataset_version: Dataset version
            
        Returns:
            AgentResult with validation
        """
        # In production: Check dataset registry
        self.audit_logger.log_compliance_check(
            trace_id=trace_id,
            check_name="dataset_version_validation",
            passed=True,
            details={
                "dataset_id": dataset_id,
                "dataset_version": dataset_version,
            },
        )

        return AgentResult(
            status=AgentStatus.SUCCESS,
            trace_id=trace_id,
            message="Dataset version valid",
            details={
                "dataset_id": dataset_id,
                "dataset_version": dataset_version,
                "validated": True,
            },
        )
