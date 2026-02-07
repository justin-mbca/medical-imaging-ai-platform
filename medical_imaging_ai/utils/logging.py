"""
Audit and diagnostic logging infrastructure for the medical imaging platform.

Ensures all inferences, model versions, and data lineage are tracked
for compliance and clinical audit trails.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4
from enum import Enum


class EventType(str, Enum):
    """Audit event types."""
    INFERENCE_START = "inference_start"
    INFERENCE_COMPLETE = "inference_complete"
    INFERENCE_FAILED = "inference_failed"
    MODEL_LOADED = "model_loaded"
    DATA_VALIDATION_PASS = "data_validation_pass"
    DATA_VALIDATION_FAIL = "data_validation_fail"
    OOD_DETECTED = "ood_detected"
    QC_CHECK_PASS = "qc_check_pass"
    QC_CHECK_FAIL = "qc_check_fail"
    HUMAN_REVIEW_REQUESTED = "human_review_requested"
    COMPLIANCE_CHECK = "compliance_check"


class AuditLogger:
    """
    Production-grade audit logger for HIPAA/regulatory compliance.
    
    Each inference is assigned a unique trace_id for end-to-end tracking.
    All critical events are logged with timestamps, versions, and context.
    """

    def __init__(
        self,
        log_path: Path,
        log_level: str = "INFO",
        console_output: bool = True,
    ):
        """
        Initialize the audit logger.
        
        Args:
            log_path: Path to audit log file
            log_level: Logging level ("DEBUG", "INFO", "WARNING", "ERROR")
            console_output: Whether to also output to stdout
        """
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        # File handler for persistent audit trail
        self.file_handler = logging.FileHandler(self.log_path)
        self.file_handler.setLevel(log_level)

        # JSON formatter for structured logs
        formatter = logging.Formatter(
            '%(message)s',
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        self.file_handler.setFormatter(formatter)

        # Logger configuration
        self.logger = logging.getLogger("audit")
        self.logger.setLevel(log_level)
        self.logger.addHandler(self.file_handler)

        # Optional console output
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(log_level)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

    def _create_event(
        self,
        event_type: EventType,
        trace_id: str,
        data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Create a structured audit event."""
        return {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "trace_id": trace_id,
            "event_type": event_type.value,
            **data,
        }

    def log_inference_start(
        self,
        trace_id: str,
        model_name: str,
        model_version: str,
        dataset_id: Optional[str] = None,
        patient_id_hash: Optional[str] = None,
    ) -> None:
        """Log the start of an inference."""
        event = self._create_event(
            EventType.INFERENCE_START,
            trace_id,
            {
                "model_name": model_name,
                "model_version": model_version,
                "dataset_id": dataset_id,
                "patient_id_hash": patient_id_hash,
            },
        )
        self.logger.info(json.dumps(event))

    def log_inference_complete(
        self,
        trace_id: str,
        model_name: str,
        model_version: str,
        inference_time_ms: float,
        output_shape: tuple,
        confidence_scores: Optional[Dict[str, float]] = None,
    ) -> None:
        """Log successful inference completion."""
        event = self._create_event(
            EventType.INFERENCE_COMPLETE,
            trace_id,
            {
                "model_name": model_name,
                "model_version": model_version,
                "inference_time_ms": inference_time_ms,
                "output_shape": str(output_shape),
                "confidence_scores": confidence_scores or {},
            },
        )
        self.logger.info(json.dumps(event))

    def log_inference_failed(
        self,
        trace_id: str,
        model_name: str,
        error_message: str,
        error_type: str,
    ) -> None:
        """Log inference failure."""
        event = self._create_event(
            EventType.INFERENCE_FAILED,
            trace_id,
            {
                "model_name": model_name,
                "error_message": error_message,
                "error_type": error_type,
            },
        )
        self.logger.error(json.dumps(event))

    def log_data_validation(
        self,
        trace_id: str,
        passed: bool,
        validation_checks: Dict[str, bool],
        errors: Optional[list] = None,
    ) -> None:
        """Log data validation results."""
        event_type = (
            EventType.DATA_VALIDATION_PASS
            if passed
            else EventType.DATA_VALIDATION_FAIL
        )
        event = self._create_event(
            event_type,
            trace_id,
            {
                "validation_checks": validation_checks,
                "errors": errors or [],
            },
        )
        log_func = self.logger.info if passed else self.logger.warning
        log_func(json.dumps(event))

    def log_ood_detection(
        self,
        trace_id: str,
        ood_score: float,
        threshold: float,
        is_ood: bool,
    ) -> None:
        """Log out-of-distribution detection."""
        event = self._create_event(
            EventType.OOD_DETECTED,
            trace_id,
            {
                "ood_score": ood_score,
                "threshold": threshold,
                "is_ood": is_ood,
            },
        )
        self.logger.warning(json.dumps(event))

    def log_qc_check(
        self,
        trace_id: str,
        check_name: str,
        passed: bool,
        details: Dict[str, Any],
    ) -> None:
        """Log quality control check."""
        event_type = EventType.QC_CHECK_PASS if passed else EventType.QC_CHECK_FAIL
        event = self._create_event(
            event_type,
            trace_id,
            {
                "check_name": check_name,
                "details": details,
            },
        )
        log_func = self.logger.info if passed else self.logger.warning
        log_func(json.dumps(event))

    def log_human_review_request(
        self,
        trace_id: str,
        reason: str,
        priority: str = "normal",
    ) -> None:
        """Log request for human review."""
        event = self._create_event(
            EventType.HUMAN_REVIEW_REQUESTED,
            trace_id,
            {
                "reason": reason,
                "priority": priority,
            },
        )
        self.logger.warning(json.dumps(event))

    def log_compliance_check(
        self,
        trace_id: str,
        check_name: str,
        passed: bool,
        details: Dict[str, Any],
    ) -> None:
        """Log compliance validation."""
        event = self._create_event(
            EventType.COMPLIANCE_CHECK,
            trace_id,
            {
                "check_name": check_name,
                "passed": passed,
                "details": details,
            },
        )
        log_func = self.logger.info if passed else self.logger.error
        log_func(json.dumps(event))


def create_trace_id() -> str:
    """Generate a unique trace ID for inference tracking."""
    return str(uuid4())


def get_logger(name: str = __name__) -> logging.Logger:
    """Get a standard Python logger."""
    return logging.getLogger(name)
