"""
Inference pipeline for production medical imaging.

Orchestrates DICOM loading, preprocessing, model inference, and QC checks.
All operations are deterministic and fully auditable.
"""

import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from medical_imaging_ai.utils import (
    PlatformConfig,
    DicomProcessor,
    DicomMetadata,
    AuditLogger,
    create_trace_id,
)
from medical_imaging_ai.models import (
    ModelRegistry,
    BaseModel,
    FoundationModelViT,
    ModelMetadata,
)


@dataclass
class InferenceResult:
    """Structured inference result with full metadata."""
    trace_id: str
    model_name: str
    model_version: str
    predictions: np.ndarray
    confidence_scores: Optional[Dict[str, float]]
    dicom_metadata: DicomMetadata
    inference_time_ms: float
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    is_ood: bool = False
    ood_score: Optional[float] = None
    requires_review: bool = False
    review_reason: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "trace_id": self.trace_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "predictions": self.predictions.tolist(),
            "confidence_scores": self.confidence_scores,
            "dicom_metadata": {
                "patient_id_hash": self.dicom_metadata.patient_id_hash,
                "study_id": self.dicom_metadata.study_id,
                "series_id": self.dicom_metadata.series_id,
                "modality": self.dicom_metadata.modality,
                "rows": self.dicom_metadata.rows,
                "columns": self.dicom_metadata.columns,
                "file_hash": self.dicom_metadata.file_hash,
            },
            "inference_time_ms": self.inference_time_ms,
            "input_shape": self.input_shape,
            "output_shape": self.output_shape,
            "is_ood": self.is_ood,
            "ood_score": self.ood_score,
            "requires_review": self.requires_review,
            "review_reason": self.review_reason,
        }


class InferencePipeline:
    """
    Deterministic medical imaging inference pipeline.
    
    Encapsulates DICOM loading, preprocessing, inference, and validation.
    """

    def __init__(
        self,
        config: PlatformConfig,
        model_registry: ModelRegistry,
        audit_logger: AuditLogger,
    ):
        """
        Initialize pipeline.
        
        Args:
            config: Platform configuration
            model_registry: Initialized model registry
            audit_logger: Audit logger instance
        """
        self.config = config
        self.model_registry = model_registry
        self.audit_logger = audit_logger
        self.dicom_processor = DicomProcessor()

        # Model cache
        self._model_cache: Dict[str, BaseModel] = {}

    def _load_model(
        self,
        model_name: str,
        model_version: str,
        model_path: Optional[Path] = None,
    ) -> BaseModel:
        """
        Load model with caching.
        
        Args:
            model_name: Model name
            model_version: Model version
            model_path: Optional path to model weights
            
        Returns:
            Loaded model instance
        """
        cache_key = f"{model_name}:{model_version}"

        # Return cached model if available
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]

        # Get metadata from registry
        metadata = self.model_registry.get_model_metadata(model_name, model_version)
        if not metadata:
            raise ValueError(f"Model {cache_key} not found in registry")

        # For now, instantiate ViT-based model
        # In production: Switch based on architecture type
        model = FoundationModelViT(metadata, model_path=model_path)
        self._model_cache[cache_key] = model

        return model

    def _validate_input(
        self,
        dicom_path: Path,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate input DICOM before processing.
        
        Args:
            dicom_path: Path to DICOM file
            
        Returns:
            Tuple of (is_valid, validation_details)
        """
        details = {}

        # Check file exists
        if not dicom_path.exists():
            return False, {"error": f"File not found: {dicom_path}"}

        # Check file is readable
        try:
            pixel_array, metadata = self.dicom_processor.load_dicom(dicom_path)
        except Exception as e:
            return False, {"error": f"Failed to load DICOM: {str(e)}"}

        # Validate image properties
        is_valid_img, img_details = self.dicom_processor.validate_dicom_image(
            pixel_array,
            expected_shape=(
                self.config.dicom.max_image_size[0],
                self.config.dicom.max_image_size[1],
            ),
        )

        details["image_validation"] = img_details
        details["metadata"] = {
            "modality": metadata.modality,
            "rows": metadata.rows,
            "columns": metadata.columns,
        }

        return is_valid_img, details

    def _detect_ood(
        self,
        image: np.ndarray,
        ood_threshold: float = 2.5,
    ) -> Tuple[bool, float]:
        """
        Simple out-of-distribution detection.
        
        Uses statistical properties to flag unusual images.
        In production: Use dedicated OOD model (Mahalanobis, energy-based, etc.)
        
        Args:
            image: Normalized image
            ood_threshold: Threshold for OOD score
            
        Returns:
            Tuple of (is_ood, ood_score)
        """
        if not self.config.pipeline.enable_ood_detection:
            return False, 0.0

        # Simple OOD heuristic: check for extreme values
        # Properly normalized images should have std close to 1
        image_std = float(np.std(image))
        ood_score = abs(image_std - 1.0) / 1.0  # Normalized distance from expected

        is_ood = ood_score > ood_threshold
        return is_ood, ood_score

    def _compute_confidence(
        self,
        predictions: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute confidence scores from model output.
        
        Args:
            predictions: Model predictions
            
        Returns:
            Dictionary of confidence scores
        """
        # Apply softmax to get probabilities
        exp_preds = np.exp(predictions - np.max(predictions, axis=-1, keepdims=True))
        probs = exp_preds / np.sum(exp_preds, axis=-1, keepdims=True)

        # Return top-2 predictions
        top_indices = np.argsort(probs[0])[-2:][::-1]
        return {
            f"class_{int(idx)}": float(probs[0, idx])
            for idx in top_indices
        }

    def run(
        self,
        dicom_path: Path,
        model_name: str,
        model_version: str,
        model_path: Optional[Path] = None,
    ) -> InferenceResult:
        """
        Execute complete inference pipeline.
        
        Args:
            dicom_path: Path to DICOM file
            model_name: Model to use
            model_version: Model version
            model_path: Optional path to model weights
            
        Returns:
            InferenceResult with predictions and metadata
            
        Raises:
            ValueError: For invalid inputs or failed processing
            TimeoutError: If inference exceeds max time
        """
        trace_id = create_trace_id()
        start_time = time.time()

        try:
            # Log inference start
            self.audit_logger.log_inference_start(
                trace_id=trace_id,
                model_name=model_name,
                model_version=model_version,
            )

            # ==================== INPUT VALIDATION ====================
            is_valid, validation_details = self._validate_input(dicom_path)
            self.audit_logger.log_data_validation(
                trace_id=trace_id,
                passed=is_valid,
                validation_checks=validation_details,
            )

            if not is_valid:
                raise ValueError(
                    f"Input validation failed: {validation_details}"
                )

            # ==================== LOAD DICOM ====================
            pixel_array, dicom_metadata = self.dicom_processor.load_dicom(
                dicom_path
            )

            # ==================== PREPROCESSING ====================
            # Normalize
            normalized = self.dicom_processor.normalize_dicom(
                pixel_array,
                method=self.config.dicom.normalization_method,
            )

            # Resize
            resized = self.dicom_processor.resize_image(
                normalized,
                target_shape=self.config.dicom.max_image_size,
            )

            # Convert to RGB (3 channels)
            rgb = self.dicom_processor.convert_to_rgb(resized, normalize=True)

            # Rearrange to (C, H, W)
            input_array = np.transpose(rgb, (2, 0, 1))

            # ==================== OOD DETECTION ====================
            is_ood, ood_score = self._detect_ood(normalized)
            if is_ood:
                self.audit_logger.log_ood_detection(
                    trace_id=trace_id,
                    ood_score=ood_score,
                    threshold=2.5,
                    is_ood=True,
                )

            # ==================== MODEL INFERENCE ====================
            # Load model
            model = self._load_model(
                model_name,
                model_version,
                model_path=model_path,
            )

            # Validate compatibility
            is_compatible, compat_msg = self.model_registry.validate_model_compatibility(
                model_name,
                model_version,
                expected_input_shape=input_array.shape,
            )

            if not is_compatible:
                raise ValueError(f"Model compatibility check failed: {compat_msg}")

            # Run inference with timing
            inference_start = time.time()
            predictions = model.forward(input_array)
            inference_time_ms = (time.time() - inference_start) * 1000

            # Check timeout
            if inference_time_ms > self.config.pipeline.max_inference_time_seconds * 1000:
                raise TimeoutError(
                    f"Inference exceeded max time: {inference_time_ms}ms"
                )

            # Compute confidence
            confidence_scores = self._compute_confidence(predictions)

            # Log successful inference
            self.audit_logger.log_inference_complete(
                trace_id=trace_id,
                model_name=model_name,
                model_version=model_version,
                inference_time_ms=inference_time_ms,
                output_shape=predictions.shape,
                confidence_scores=confidence_scores,
            )

            # ==================== DETERMINE REVIEW NECESSITY ====================
            requires_review = is_ood
            review_reason = "Out-of-distribution detected" if is_ood else None

            # Build result
            total_time_ms = (time.time() - start_time) * 1000

            return InferenceResult(
                trace_id=trace_id,
                model_name=model_name,
                model_version=model_version,
                predictions=predictions,
                confidence_scores=confidence_scores,
                dicom_metadata=dicom_metadata,
                inference_time_ms=inference_time_ms,
                input_shape=input_array.shape,
                output_shape=predictions.shape,
                is_ood=is_ood,
                ood_score=ood_score,
                requires_review=requires_review,
                review_reason=review_reason,
            )

        except Exception as e:
            # Log failure
            self.audit_logger.log_inference_failed(
                trace_id=trace_id,
                model_name=model_name,
                error_message=str(e),
                error_type=type(e).__name__,
            )
            raise
