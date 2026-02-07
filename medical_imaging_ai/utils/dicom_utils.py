"""
DICOM image processing and utility functions.

Handles loading, normalization, and validation of DICOM files
while maintaining metadata for traceability.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
from dataclasses import dataclass
import hashlib


@dataclass
class DicomMetadata:
    """Metadata extracted from DICOM file."""
    file_path: str
    patient_id_hash: str  # De-identified
    study_id: str
    series_id: str
    sop_instance_uid: str
    modality: str
    bits_allocated: int
    bits_stored: int
    photometric_interpretation: str
    rows: int
    columns: int
    file_hash: str  # For integrity verification


class DicomProcessor:
    """Process and normalize DICOM images for inference."""

    @staticmethod
    def hash_patient_id(patient_id: str, salt: str = "medical_ai") -> str:
        """
        Hash patient ID for de-identification.
        
        NOTE: For production, use proper de-identification with audit trail.
        This is a simplified example.
        """
        combined = f"{patient_id}{salt}"
        return hashlib.sha256(combined.encode()).hexdigest()[:16]

    @staticmethod
    def load_dicom(file_path: Path) -> Tuple[np.ndarray, DicomMetadata]:
        """
        Load DICOM file and extract metadata.
        
        Args:
            file_path: Path to DICOM file
            
        Returns:
            Tuple of (image_array, metadata)
            
        Raises:
            ImportError: If pydicom is not installed
            FileNotFoundError: If file doesn't exist
            ValueError: If file is not a valid DICOM
        """
        try:
            import pydicom
        except ImportError:
            raise ImportError(
                "pydicom required for DICOM processing. "
                "Install with: pip install pydicom"
            )

        if not file_path.exists():
            raise FileNotFoundError(f"DICOM file not found: {file_path}")

        # Load DICOM
        dcm = pydicom.dcmread(file_path)

        # Extract pixel array (may raise if multi-frame or special format)
        pixel_array = dcm.pixel_array.astype(np.float32)

        # Compute file hash for integrity verification
        with open(file_path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()[:16]

        # Extract and hash patient ID
        patient_id = getattr(dcm, "PatientID", "UNKNOWN")
        patient_id_hash = DicomProcessor.hash_patient_id(patient_id)

        # Build metadata
        metadata = DicomMetadata(
            file_path=str(file_path),
            patient_id_hash=patient_id_hash,
            study_id=getattr(dcm, "StudyInstanceUID", "UNKNOWN"),
            series_id=getattr(dcm, "SeriesInstanceUID", "UNKNOWN"),
            sop_instance_uid=getattr(dcm, "SOPInstanceUID", "UNKNOWN"),
            modality=getattr(dcm, "Modality", "UNKNOWN"),
            bits_allocated=int(getattr(dcm, "BitsAllocated", 16)),
            bits_stored=int(getattr(dcm, "BitsStored", 16)),
            photometric_interpretation=getattr(
                dcm, "PhotometricInterpretation", "MONOCHROME2"
            ),
            rows=int(getattr(dcm, "Rows", 0)),
            columns=int(getattr(dcm, "Columns", 0)),
            file_hash=file_hash,
        )

        return pixel_array, metadata

    @staticmethod
    def normalize_dicom(
        image: np.ndarray,
        method: str = "standardization",
        percentile_range: Tuple[float, float] = (2, 98),
    ) -> np.ndarray:
        """
        Normalize DICOM image for model inference.
        
        Args:
            image: Raw pixel array
            method: "standardization" (z-score) or "minmax" [0, 1]
            percentile_range: For robust normalization
            
        Returns:
            Normalized image array
        """
        # Handle potential NaN/Inf
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)

        if method == "standardization":
            # Z-score normalization with percentile-based clipping
            p_low, p_high = np.percentile(image, percentile_range)
            image = np.clip(image, p_low, p_high)
            mean = image.mean()
            std = image.std() + 1e-8  # Avoid division by zero
            return (image - mean) / std

        elif method == "minmax":
            # Min-max scaling with percentile clipping
            p_low, p_high = np.percentile(image, percentile_range)
            image = np.clip(image, p_low, p_high)
            min_val = image.min()
            max_val = image.max() + 1e-8
            return (image - min_val) / (max_val - min_val)

        else:
            raise ValueError(f"Unknown normalization method: {method}")

    @staticmethod
    def resize_image(
        image: np.ndarray,
        target_shape: Tuple[int, int],
        interpolation: str = "bilinear",
    ) -> np.ndarray:
        """
        Resize image to target shape.
        
        Args:
            image: 2D image array
            target_shape: (height, width)
            interpolation: "bilinear" or "nearest"
            
        Returns:
            Resized image
        """
        try:
            from scipy.ndimage import zoom
        except ImportError:
            raise ImportError(
                "scipy required for image resizing. "
                "Install with: pip install scipy"
            )

        if image.ndim != 2:
            raise ValueError(f"Expected 2D image, got {image.ndim}D")

        current_shape = image.shape
        zoom_factors = (
            target_shape[0] / current_shape[0],
            target_shape[1] / current_shape[1],
        )

        order = 1 if interpolation == "bilinear" else 0
        return zoom(image, zoom_factors, order=order)

    @staticmethod
    def convert_to_rgb(
        image: np.ndarray,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Convert grayscale DICOM to RGB for models expecting 3 channels.
        
        Args:
            image: 2D grayscale image
            normalize: If True, normalize to [0, 1]
            
        Returns:
            RGB image (H, W, 3)
        """
        if image.ndim != 2:
            raise ValueError(f"Expected 2D image, got {image.ndim}D")

        # Normalize to [0, 1] if needed
        if normalize:
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)

        # Replicate to 3 channels
        return np.stack([image, image, image], axis=-1)

    @staticmethod
    def validate_dicom_image(
        image: np.ndarray,
        expected_shape: Optional[Tuple[int, int]] = None,
        min_value: float = -100,
        max_value: float = 4000,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate DICOM image for inference readiness.
        
        Args:
            image: Image array to validate
            expected_shape: If provided, check shape matches
            min_value: Expected minimum pixel value
            max_value: Expected maximum pixel value
            
        Returns:
            Tuple of (is_valid, validation_details)
        """
        details = {}
        is_valid = True

        # Check dimensions
        if image.ndim != 2:
            is_valid = False
            details["invalid_dimensions"] = f"Expected 2D, got {image.ndim}D"

        # Check for NaN/Inf
        if np.isnan(image).any() or np.isinf(image).any():
            is_valid = False
            details["nan_or_inf_values"] = True

        # Check value range
        if image.min() < min_value or image.max() > max_value:
            is_valid = False
            details["out_of_range"] = {
                "min": float(image.min()),
                "max": float(image.max()),
                "expected_min": min_value,
                "expected_max": max_value,
            }

        # Check shape if provided
        if expected_shape is not None and image.shape != expected_shape:
            is_valid = False
            details["shape_mismatch"] = {
                "expected": expected_shape,
                "actual": image.shape,
            }

        details["valid"] = is_valid
        return is_valid, details
