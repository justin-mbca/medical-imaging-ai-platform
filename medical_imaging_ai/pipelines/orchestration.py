"""
Orchestration layer using LangGraph for workflow management.

Orchestrates QC checks, fallback handling, human-in-the-loop review,
and routing to explanation modules. NO diagnostic decisions are made by LLM.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, List
from pathlib import Path
from enum import Enum
import json


class WorkflowState(str, Enum):
    """Workflow state machine."""
    INPUT_VALIDATION = "input_validation"
    INFERENCE = "inference"
    QC_CHECK = "qc_check"
    OOD_DETECTION = "ood_detection"
    HUMAN_REVIEW = "human_review"
    EXPLANATION_GENERATION = "explanation_generation"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class OrchestrationState:
    """State object passed through orchestration workflow."""
    trace_id: str
    current_state: WorkflowState
    dicom_path: str
    model_name: str
    model_version: str
    
    # Results and intermediate data
    inference_result: Optional[Dict[str, Any]] = None
    validation_passed: bool = False
    qc_passed: bool = False
    is_ood: bool = False
    requires_human_review: bool = False
    human_review_reason: Optional[str] = None
    explanation: Optional[Dict[str, Any]] = None
    
    # Error tracking
    error_message: Optional[str] = None
    error_type: Optional[str] = None
    
    # Audit trail
    step_history: List[Dict[str, Any]] = field(default_factory=list)


class LangGraphOrchestrator:
    """
    Orchestration engine using explicit state machine.
    
    In production: Integrate with actual LangGraph library.
    This is a simplified version showing the workflow structure.
    """

    def __init__(self, config: Any, audit_logger: Any):
        """
        Initialize orchestrator.
        
        Args:
            config: PlatformConfig
            audit_logger: AuditLogger instance
        """
        self.config = config
        self.audit_logger = audit_logger
        self.inference_pipeline = None  # Set by caller

    def _record_step(
        self,
        state: OrchestrationState,
        step: str,
        details: Dict[str, Any],
    ) -> None:
        """Record step in audit trail."""
        state.step_history.append({
            "step": step,
            "details": details,
        })

    def _input_validation_node(
        self,
        state: OrchestrationState,
    ) -> OrchestrationState:
        """Validate input DICOM."""
        try:
            from medical_imaging_ai.utils import DicomProcessor

            processor = DicomProcessor()
            dicom_path = Path(state.dicom_path)

            # Validate file exists and is readable
            if not dicom_path.exists():
                raise FileNotFoundError(f"DICOM not found: {dicom_path}")

            # Load and validate
            pixel_array, metadata = processor.load_dicom(dicom_path)
            is_valid, details = processor.validate_dicom_image(
                pixel_array,
                expected_shape=self.config.dicom.max_image_size,
            )

            state.validation_passed = is_valid
            self._record_step(
                state,
                "input_validation",
                {"passed": is_valid, "details": details},
            )

            if not is_valid:
                state.error_message = f"Input validation failed: {details}"
                state.current_state = WorkflowState.FAILED
            else:
                state.current_state = WorkflowState.INFERENCE

        except Exception as e:
            state.error_message = str(e)
            state.error_type = type(e).__name__
            state.current_state = WorkflowState.FAILED
            self._record_step(state, "input_validation", {"error": str(e)})

        return state

    def _inference_node(
        self,
        state: OrchestrationState,
    ) -> OrchestrationState:
        """Run model inference."""
        if not state.validation_passed:
            state.current_state = WorkflowState.FAILED
            return state

        try:
            # Run inference pipeline
            result = self.inference_pipeline.run(
                dicom_path=Path(state.dicom_path),
                model_name=state.model_name,
                model_version=state.model_version,
            )

            # Store result
            state.inference_result = result.to_dict()
            state.is_ood = result.is_ood

            self._record_step(
                state,
                "inference",
                {
                    "inference_time_ms": result.inference_time_ms,
                    "output_shape": result.output_shape,
                    "is_ood": result.is_ood,
                },
            )

            state.current_state = WorkflowState.QC_CHECK

        except Exception as e:
            state.error_message = str(e)
            state.error_type = type(e).__name__
            state.current_state = WorkflowState.FAILED
            self._record_step(state, "inference", {"error": str(e)})

        return state

    def _qc_check_node(
        self,
        state: OrchestrationState,
    ) -> OrchestrationState:
        """Run quality control checks."""
        if not state.inference_result:
            state.current_state = WorkflowState.FAILED
            return state

        try:
            # Basic QC checks (placeholder)
            qc_results = {
                "confidence_check": (
                    max(state.inference_result["confidence_scores"].values()) > 0.5
                ),
                "inference_time_check": (
                    state.inference_result["inference_time_ms"]
                    < self.config.pipeline.max_inference_time_seconds * 1000
                ),
            }

            state.qc_passed = all(qc_results.values())

            self.audit_logger.log_qc_check(
                trace_id=state.trace_id,
                check_name="inference_qc",
                passed=state.qc_passed,
                details=qc_results,
            )

            self._record_step(state, "qc_check", {"passed": state.qc_passed})

            # Determine next state
            if state.is_ood:
                state.current_state = WorkflowState.OOD_DETECTION
            else:
                state.current_state = WorkflowState.EXPLANATION_GENERATION

        except Exception as e:
            state.error_message = str(e)
            state.error_type = type(e).__name__
            state.current_state = WorkflowState.FAILED

        return state

    def _ood_detection_node(
        self,
        state: OrchestrationState,
    ) -> OrchestrationState:
        """Handle out-of-distribution detection."""
        if state.inference_result and state.inference_result.get("is_ood"):
            state.requires_human_review = True
            state.human_review_reason = (
                f"OOD detection: score={state.inference_result.get('ood_score')}"
            )

            self.audit_logger.log_human_review_request(
                trace_id=state.trace_id,
                reason=state.human_review_reason,
                priority="high",
            )

            self._record_step(
                state,
                "ood_detection",
                {"requires_review": True, "reason": state.human_review_reason},
            )

            state.current_state = WorkflowState.HUMAN_REVIEW
        else:
            state.current_state = WorkflowState.EXPLANATION_GENERATION

        return state

    def _human_review_node(
        self,
        state: OrchestrationState,
    ) -> OrchestrationState:
        """Placeholder for human review workflow."""
        self._record_step(
            state,
            "human_review_request",
            {"reason": state.human_review_reason},
        )

        # In production: Integrate with review system (e.g., PACS, workflow engine)
        # For now: Mark as requiring manual intervention
        state.current_state = WorkflowState.EXPLANATION_GENERATION

        return state

    def _explanation_generation_node(
        self,
        state: OrchestrationState,
    ) -> OrchestrationState:
        """Generate explanations via RAG."""
        if not state.inference_result:
            state.current_state = WorkflowState.COMPLETE
            return state

        try:
            # For now: Simple structured explanation
            # In production: Use RAG module for clinical context
            explanation = {
                "model_predictions": state.inference_result["confidence_scores"],
                "inference_time_ms": state.inference_result["inference_time_ms"],
                "requires_review": state.requires_human_review,
                "review_reason": state.human_review_reason,
                "advisory": (
                    "This is model output. Clinical validation by qualified radiologist is required."
                ),
            }

            state.explanation = explanation

            self._record_step(
                state,
                "explanation_generation",
                {"explanation_generated": True},
            )

            state.current_state = WorkflowState.COMPLETE

        except Exception as e:
            state.error_message = str(e)
            state.error_type = type(e).__name__
            state.current_state = WorkflowState.FAILED

        return state

    def orchestrate(
        self,
        trace_id: str,
        dicom_path: str,
        model_name: str,
        model_version: str,
    ) -> OrchestrationState:
        """
        Execute complete orchestration workflow.
        
        Args:
            trace_id: Unique trace ID
            dicom_path: Path to DICOM file
            model_name: Model name
            model_version: Model version
            
        Returns:
            Final orchestration state
        """
        state = OrchestrationState(
            trace_id=trace_id,
            current_state=WorkflowState.INPUT_VALIDATION,
            dicom_path=dicom_path,
            model_name=model_name,
            model_version=model_version,
        )

        # Execute workflow state machine
        while state.current_state != WorkflowState.COMPLETE and state.current_state != WorkflowState.FAILED:
            if state.current_state == WorkflowState.INPUT_VALIDATION:
                state = self._input_validation_node(state)
            elif state.current_state == WorkflowState.INFERENCE:
                state = self._inference_node(state)
            elif state.current_state == WorkflowState.QC_CHECK:
                state = self._qc_check_node(state)
            elif state.current_state == WorkflowState.OOD_DETECTION:
                state = self._ood_detection_node(state)
            elif state.current_state == WorkflowState.HUMAN_REVIEW:
                state = self._human_review_node(state)
            elif state.current_state == WorkflowState.EXPLANATION_GENERATION:
                state = self._explanation_generation_node(state)

        return state
