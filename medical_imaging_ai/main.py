"""
Main entry point for medical imaging AI platform.

Demonstrates complete inference workflow with orchestration,
agents, explainability, and audit logging.
"""

import json
from pathlib import Path
from typing import Optional

from medical_imaging_ai.utils import (
    PlatformConfig,
    AuditLogger,
    create_trace_id,
)
from medical_imaging_ai.models import ModelRegistry, ModelMetadata
from medical_imaging_ai.pipelines import InferencePipeline
from medical_imaging_ai.pipelines.orchestration import LangGraphOrchestrator
from medical_imaging_ai.agents import (
    ImagingAnalysisAgent,
    QualityControlAgent,
    ComplianceAgent,
)
from medical_imaging_ai.rag import ExplainabilityModule


class MedicalImagingPlatform:
    """
    Main platform class orchestrating all components.
    
    This is the top-level interface for inference requests.
    """

    def __init__(self, config: Optional[PlatformConfig] = None):
        """
        Initialize platform.
        
        Args:
            config: PlatformConfig (uses env defaults if None)
        """
        self.config = config or PlatformConfig.from_env()

        # Initialize components
        self._init_logging()
        self._init_model_registry()
        self._init_inference_pipeline()
        self._init_orchestrator()
        self._init_agents()
        self._init_explainability()

    def _init_logging(self) -> None:
        """Initialize audit logging."""
        log_path = Path(self.config.audit.audit_log_path)
        self.audit_logger = AuditLogger(
            log_path=log_path,
            log_level=self.config.audit.log_level,
            console_output=True,
        )

    def _init_model_registry(self) -> None:
        """Initialize model registry."""
        registry_path = Path("./models/registry")
        self.model_registry = ModelRegistry(registry_path=registry_path)

    def _init_inference_pipeline(self) -> None:
        """Initialize inference pipeline."""
        self.inference_pipeline = InferencePipeline(
            config=self.config,
            model_registry=self.model_registry,
            audit_logger=self.audit_logger,
        )

    def _init_orchestrator(self) -> None:
        """Initialize orchestration layer."""
        self.orchestrator = LangGraphOrchestrator(
            config=self.config,
            audit_logger=self.audit_logger,
        )
        self.orchestrator.inference_pipeline = self.inference_pipeline

    def _init_agents(self) -> None:
        """Initialize agents."""
        self.imaging_agent = ImagingAnalysisAgent(
            inference_pipeline=self.inference_pipeline,
            audit_logger=self.audit_logger,
        )
        self.qc_agent = QualityControlAgent(
            audit_logger=self.audit_logger,
        )
        self.compliance_agent = ComplianceAgent(
            model_registry=self.model_registry,
            audit_logger=self.audit_logger,
        )

    def _init_explainability(self) -> None:
        """Initialize explainability module."""
        self.explainability = ExplainabilityModule(
            config=self.config,
        )

    def register_model(
        self,
        model_name: str,
        model_version: str,
        architecture: str,
        model_type: str = "classification",
        model_path: Optional[Path] = None,
    ) -> None:
        """
        Register a model in the registry.
        
        Args:
            model_name: Name of model
            model_version: Version string
            architecture: Architecture type (ViT, ResNet, etc.)
            model_type: classification, segmentation, or detection
            model_path: Path to model weights (optional)
        """
        metadata = ModelMetadata(
            model_name=model_name,
            model_version=model_version,
            model_type=model_type,
            architecture=architecture,
            framework="pytorch",
            deterministic=True,
            gdpr_compliant=True,
            registered_by="system",
        )

        self.model_registry.register_model(metadata, model_path=model_path)
        print(f"Registered model: {model_name}:{model_version}")

    def run_inference(
        self,
        dicom_path: str,
        model_name: str,
        model_version: str,
        enable_explainability: bool = True,
    ) -> dict:
        """
        Execute complete inference workflow.
        
        Args:
            dicom_path: Path to DICOM file
            model_name: Model to use
            model_version: Model version
            enable_explainability: Whether to generate explanations
            
        Returns:
            Complete inference result with explanations and audit trail
        """
        trace_id = create_trace_id()

        print(f"\n{'='*60}")
        print(f"Medical Imaging AI Platform - Inference Request")
        print(f"{'='*60}")
        print(f"Trace ID: {trace_id}")
        print(f"DICOM Path: {dicom_path}")
        print(f"Model: {model_name}:{model_version}")
        print(f"{'='*60}\n")

        # Step 1: Compliance validation
        print("[1/5] Compliance validation...")
        compliance_result = self.compliance_agent.validate_model(
            trace_id=trace_id,
            model_name=model_name,
            model_version=model_version,
        )
        print(f"  ✓ {compliance_result.status.value}")

        if compliance_result.status.value == "validation_failed":
            return {
                "trace_id": trace_id,
                "status": "failed",
                "error": compliance_result.message,
            }

        # Step 2: Input QC validation
        print("[2/5] Input quality control...")
        qc_result = self.qc_agent.validate_input(
            trace_id=trace_id,
            dicom_path=dicom_path,
            config=self.config,
        )
        print(f"  ✓ {qc_result.status.value}")

        if qc_result.status.value == "validation_failed":
            return {
                "trace_id": trace_id,
                "status": "failed",
                "error": qc_result.message,
            }

        # Step 3: Orchestrated inference with agents
        print("[3/5] Orchestrated inference pipeline...")
        orchestration_state = self.orchestrator.orchestrate(
            trace_id=trace_id,
            dicom_path=dicom_path,
            model_name=model_name,
            model_version=model_version,
        )

        if orchestration_state.error_message:
            return {
                "trace_id": trace_id,
                "status": "failed",
                "error": orchestration_state.error_message,
            }

        print(f"  ✓ Workflow completed: {orchestration_state.current_state.value}")

        # Step 4: Generate explanations
        print("[4/5] Generating explanations...")
        explanation = None
        if enable_explainability and orchestration_state.inference_result:
            explanation = self.explainability.generate_explanation(
                trace_id=trace_id,
                model_name=model_name,
                model_predictions=orchestration_state.inference_result[
                    "confidence_scores"
                ],
            )
            print(f"  ✓ Explanations generated with RAG context")

        # Step 5: Build final result
        print("[5/5] Finalizing audit trail...")
        result = {
            "trace_id": trace_id,
            "status": "success",
            "inference": orchestration_state.inference_result,
            "explanation": explanation,
            "requires_human_review": orchestration_state.requires_human_review,
            "human_review_reason": orchestration_state.human_review_reason,
            "audit_trail": {
                "steps": orchestration_state.step_history,
                "compliance_validated": True,
                "model_versioning": f"{model_name}:{model_version}",
            },
        }

        print(f"\n✓ Inference completed successfully")
        print(f"  Review required: {result['requires_human_review']}")
        print(f"{'='*60}\n")

        return result


def main():
    """Example usage of the platform."""
    print("\nMedical Imaging AI Platform - Demo\n")

    # Initialize platform
    config = PlatformConfig.from_env()
    platform = MedicalImagingPlatform(config=config)

    # Register a sample model
    platform.register_model(
        model_name="brain-mri-classifier",
        model_version="1.0.0",
        architecture="ViT",
        model_type="classification",
    )

    # Example: Run inference on a test DICOM
    # Note: In production, use real DICOM files
    test_dicom = Path("./data/raw/sample.dcm")

    if not test_dicom.exists():
        print(f"\nNote: Test DICOM not found at {test_dicom}")
        print("To run inference, provide a valid DICOM file path.\n")
        print("Example usage:")
        print("  result = platform.run_inference(")
        print("    dicom_path='path/to/image.dcm',")
        print("    model_name='brain-mri-classifier',")
        print("    model_version='1.0.0',")
        print("  )\n")
    else:
        # Run inference
        result = platform.run_inference(
            dicom_path=str(test_dicom),
            model_name="brain-mri-classifier",
            model_version="1.0.0",
            enable_explainability=True,
        )

        # Display results
        print("\nFinal Result:")
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
