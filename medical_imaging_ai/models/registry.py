"""
Model abstraction and registry for deterministic medical imaging inference.

Provides a foundation for consistent model loading, versioning, and tracking.
All inference through this layer is deterministic and auditable.
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from datetime import datetime
import hashlib

import numpy as np


@dataclass
class ModelMetadata:
    """Complete model metadata for audit and compliance."""
    model_name: str
    model_version: str
    model_type: str  # "classification", "segmentation", "detection"
    architecture: str  # "ViT", "ResNet", "UNet", etc.
    input_shape: Tuple[int, ...] = (3, 224, 224)
    output_shape: Tuple[int, ...] = (1000,)
    num_parameters: int = 0
    training_dataset: Optional[str] = None
    training_dataset_version: Optional[str] = None
    registration_timestamp: str = None
    registered_by: str = "system"
    model_hash: Optional[str] = None  # For integrity verification
    framework: str = "pytorch"  # "pytorch", "tensorflow", etc.
    requires_preprocessor: bool = True
    supports_batch_inference: bool = True
    deterministic: bool = True
    gdpr_compliant: bool = True
    inference_time_ms_mean: Optional[float] = None
    inference_time_ms_std: Optional[float] = None

    def __post_init__(self):
        if self.registration_timestamp is None:
            self.registration_timestamp = datetime.utcnow().isoformat() + "Z"

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=2)


class BaseModel(ABC):
    """
    Abstract base for all model types.
    
    Enforces deterministic inference and proper error handling.
    """

    def __init__(self, metadata: ModelMetadata, seed: int = 42):
        """
        Initialize model.
        
        Args:
            metadata: Model metadata
            seed: Random seed for deterministic behavior
        """
        self.metadata = metadata
        self.seed = seed
        self._set_seed()

    def _set_seed(self) -> None:
        """Set random seed for determinism."""
        try:
            import torch
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
        except ImportError:
            pass

        np.random.seed(self.seed)

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Deterministic forward pass.
        
        Args:
            x: Input array (preprocessed)
            
        Returns:
            Output array (logits or predictions)
        """
        pass

    @abstractmethod
    def load_weights(self, path: Path) -> None:
        """Load model weights from path."""
        pass

    @abstractmethod
    def get_inference_time_estimate(self) -> float:
        """Return approximate inference time in milliseconds."""
        pass

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Make model callable."""
        return self.forward(x)


class FoundationModelViT(BaseModel):
    """
    Vision Transformer foundation model for medical imaging.
    
    Placeholder for PyTorch-based ViT. In production, integrate
    with pre-trained models (e.g., from timm or huggingface).
    """

    def __init__(
        self,
        metadata: ModelMetadata,
        model_path: Optional[Path] = None,
        seed: int = 42,
    ):
        """
        Initialize ViT foundation model.
        
        Args:
            metadata: Model metadata
            model_path: Path to pretrained weights
            seed: Random seed
        """
        super().__init__(metadata, seed)
        self.model = None
        self.device = "cpu"
        
        # In production: Load from path
        if model_path and model_path.exists():
            self.load_weights(model_path)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through ViT.
        
        Args:
            x: Preprocessed image (C, H, W) or (B, C, H, W)
            
        Returns:
            Features or logits
        """
        try:
            import torch
        except ImportError:
            raise ImportError("PyTorch required. Install with: pip install torch")

        # Ensure batch dimension
        if x.ndim == 3:
            x = np.expand_dims(x, 0)

        # Convert to torch
        x_tensor = torch.from_numpy(x).float().to(self.device)

        # Model forward (placeholder)
        # In production: Use actual ViT forward pass
        # For now, return random features matching expected shape
        with torch.no_grad():
            # Output shape: (batch_size, num_classes) or (batch_size, embedding_dim)
            batch_size = x_tensor.shape[0]
            output_size = self.metadata.output_shape[0]
            output = torch.randn(batch_size, output_size, device=self.device)

        return output.cpu().numpy()

    def load_weights(self, path: Path) -> None:
        """Load model weights."""
        if not path.exists():
            raise FileNotFoundError(f"Model weights not found: {path}")
        
        try:
            import torch
            self.model = torch.load(path, map_location=self.device)
        except Exception as e:
            raise ValueError(f"Failed to load model weights: {e}")

    def get_inference_time_estimate(self) -> float:
        """Return estimated inference time."""
        return self.metadata.inference_time_ms_mean or 100.0


class ModelRegistry:
    """
    Central registry for all models in the platform.
    
    Manages model metadata, versioning, and loading with full audit trail.
    """

    def __init__(self, registry_path: Path = None):
        """
        Initialize model registry.
        
        Args:
            registry_path: Path to store registry metadata
        """
        self.registry_path = registry_path or Path("./models/registry")
        self.registry_path.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.registry_path / "models.json"
        self._models: Dict[str, ModelMetadata] = {}
        self._load_registry()

    def _load_registry(self) -> None:
        """Load existing registry from disk."""
        if self.metadata_file.exists():
            with open(self.metadata_file, "r") as f:
                data = json.load(f)
                for entry in data.get("models", []):
                    metadata = ModelMetadata(**entry)
                    key = f"{metadata.model_name}:{metadata.model_version}"
                    self._models[key] = metadata

    def _save_registry(self) -> None:
        """Persist registry to disk."""
        data = {
            "last_updated": datetime.utcnow().isoformat() + "Z",
            "models": [m.to_dict() for m in self._models.values()],
        }
        with open(self.metadata_file, "w") as f:
            json.dump(data, f, indent=2)

    def register_model(
        self,
        metadata: ModelMetadata,
        model_path: Optional[Path] = None,
    ) -> None:
        """
        Register a model in the registry.
        
        Args:
            metadata: Complete model metadata
            model_path: Optional path to model weights (for integrity check)
        """
        key = f"{metadata.model_name}:{metadata.model_version}"

        # Compute hash if model path provided
        if model_path and model_path.exists():
            with open(model_path, "rb") as f:
                metadata.model_hash = hashlib.sha256(f.read()).hexdigest()[:16]

        self._models[key] = metadata
        self._save_registry()

    def get_model_metadata(
        self,
        model_name: str,
        model_version: Optional[str] = None,
    ) -> Optional[ModelMetadata]:
        """
        Retrieve model metadata.
        
        Args:
            model_name: Name of model
            model_version: Specific version (if None, get latest)
            
        Returns:
            ModelMetadata or None if not found
        """
        if model_version:
            key = f"{model_name}:{model_version}"
            return self._models.get(key)

        # Find latest version
        matching = [
            (k, v) for k, v in self._models.items()
            if k.startswith(f"{model_name}:")
        ]
        if not matching:
            return None

        # Sort by version (assumes semantic versioning)
        matching.sort(key=lambda x: x[0], reverse=True)
        return matching[0][1]

    def list_models(self, model_name: Optional[str] = None) -> List[ModelMetadata]:
        """
        List all registered models.
        
        Args:
            model_name: Filter by model name
            
        Returns:
            List of ModelMetadata
        """
        models = list(self._models.values())
        if model_name:
            models = [m for m in models if m.model_name == model_name]
        return sorted(models, key=lambda m: m.registration_timestamp, reverse=True)

    def get_model_info(self, model_name: str, model_version: str) -> Dict[str, Any]:
        """Get comprehensive model information."""
        metadata = self.get_model_metadata(model_name, model_version)
        if not metadata:
            raise ValueError(f"Model {model_name}:{model_version} not found")
        return metadata.to_dict()

    def validate_model_compatibility(
        self,
        model_name: str,
        model_version: str,
        expected_input_shape: Tuple[int, ...],
    ) -> Tuple[bool, str]:
        """
        Validate model is compatible with expected input.
        
        Args:
            model_name: Model name
            model_version: Model version
            expected_input_shape: Expected input shape
            
        Returns:
            Tuple of (is_compatible, message)
        """
        metadata = self.get_model_metadata(model_name, model_version)
        if not metadata:
            return False, f"Model {model_name}:{model_version} not found"

        if metadata.input_shape != expected_input_shape:
            return False, (
                f"Shape mismatch: model expects {metadata.input_shape}, "
                f"got {expected_input_shape}"
            )

        return True, "Compatible"
