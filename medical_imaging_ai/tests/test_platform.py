"""
Unit tests for medical imaging AI platform.

Tests cover core components: models, pipelines, agents, and orchestration.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from medical_imaging_ai.utils import (
    PlatformConfig,
    AuditLogger,
    create_trace_id,
)
from medical_imaging_ai.models import ModelRegistry, ModelMetadata
from medical_imaging_ai.agents import (
    ComplianceAgent,
    QualityControlAgent,
    AgentStatus,
)


class TestConfiguration(unittest.TestCase):
    """Test configuration management."""

    def test_config_from_env(self):
        """Test loading config from environment."""
        config = PlatformConfig.from_env()
        self.assertIsNotNone(config)
        self.assertIsNotNone(config.mlflow)
        self.assertIsNotNone(config.dicom)
        self.assertIsNotNone(config.pipeline)

    def test_config_to_dict(self):
        """Test config serialization."""
        config = PlatformConfig.from_env()
        config_dict = config.to_dict()
        self.assertIsInstance(config_dict, dict)
        self.assertIn("environment", config_dict)


class TestAuditLogging(unittest.TestCase):
    """Test audit logging functionality."""

    def setUp(self):
        """Set up test logger."""
        self.temp_dir = TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "audit.log"
        self.logger = AuditLogger(log_path=self.log_path)

    def tearDown(self):
        """Clean up."""
        self.temp_dir.cleanup()

    def test_trace_id_generation(self):
        """Test trace ID creation."""
        trace_id = create_trace_id()
        self.assertIsInstance(trace_id, str)
        self.assertGreater(len(trace_id), 0)

    def test_inference_logging(self):
        """Test inference logging."""
        trace_id = create_trace_id()
        self.logger.log_inference_start(
            trace_id=trace_id,
            model_name="test-model",
            model_version="1.0.0",
        )
        self.assertTrue(self.log_path.exists())

    def test_data_validation_logging(self):
        """Test data validation logging."""
        trace_id = create_trace_id()
        self.logger.log_data_validation(
            trace_id=trace_id,
            passed=True,
            validation_checks={"check1": True},
        )
        self.assertTrue(self.log_path.exists())


class TestModelRegistry(unittest.TestCase):
    """Test model registry functionality."""

    def setUp(self):
        """Set up test registry."""
        self.temp_dir = TemporaryDirectory()
        self.registry = ModelRegistry(
            registry_path=Path(self.temp_dir.name)
        )

    def tearDown(self):
        """Clean up."""
        self.temp_dir.cleanup()

    def test_register_model(self):
        """Test model registration."""
        metadata = ModelMetadata(
            model_name="test-classifier",
            model_version="1.0.0",
            model_type="classification",
            architecture="ViT",
        )
        self.registry.register_model(metadata)

        # Verify registration
        retrieved = self.registry.get_model_metadata(
            "test-classifier",
            "1.0.0",
        )
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.model_name, "test-classifier")

    def test_list_models(self):
        """Test listing models."""
        metadata = ModelMetadata(
            model_name="test-classifier",
            model_version="1.0.0",
            model_type="classification",
            architecture="ViT",
        )
        self.registry.register_model(metadata)

        models = self.registry.list_models()
        self.assertGreater(len(models), 0)

    def test_model_compatibility(self):
        """Test model compatibility checking."""
        metadata = ModelMetadata(
            model_name="test-classifier",
            model_version="1.0.0",
            model_type="classification",
            architecture="ViT",
            input_shape=(3, 224, 224),
        )
        self.registry.register_model(metadata)

        # Compatible shape
        is_compatible, msg = self.registry.validate_model_compatibility(
            "test-classifier",
            "1.0.0",
            (3, 224, 224),
        )
        self.assertTrue(is_compatible)

        # Incompatible shape
        is_compatible, msg = self.registry.validate_model_compatibility(
            "test-classifier",
            "1.0.0",
            (3, 512, 512),
        )
        self.assertFalse(is_compatible)


class TestComplianceAgent(unittest.TestCase):
    """Test compliance agent."""

    def setUp(self):
        """Set up test compliance agent."""
        self.temp_dir = TemporaryDirectory()
        self.registry = ModelRegistry(
            registry_path=Path(self.temp_dir.name)
        )
        self.log_path = Path(self.temp_dir.name) / "audit.log"
        self.audit_logger = AuditLogger(log_path=self.log_path)
        self.agent = ComplianceAgent(
            model_registry=self.registry,
            audit_logger=self.audit_logger,
        )

    def tearDown(self):
        """Clean up."""
        self.temp_dir.cleanup()

    def test_validate_model_success(self):
        """Test successful model validation."""
        # Register model
        metadata = ModelMetadata(
            model_name="test-model",
            model_version="1.0.0",
            model_type="classification",
            architecture="ViT",
        )
        self.registry.register_model(metadata)

        # Validate
        trace_id = create_trace_id()
        result = self.agent.validate_model(
            trace_id=trace_id,
            model_name="test-model",
            model_version="1.0.0",
        )

        self.assertEqual(result.status, AgentStatus.SUCCESS)
        self.assertIn("model_name", result.details)

    def test_validate_model_failure(self):
        """Test failed model validation."""
        trace_id = create_trace_id()
        result = self.agent.validate_model(
            trace_id=trace_id,
            model_name="nonexistent-model",
            model_version="1.0.0",
        )

        self.assertEqual(result.status, AgentStatus.VALIDATION_FAILED)

    def test_validate_dataset_version(self):
        """Test dataset version validation."""
        trace_id = create_trace_id()
        result = self.agent.validate_dataset_version(
            trace_id=trace_id,
            dataset_id="test-dataset",
            dataset_version="1.0.0",
        )

        self.assertEqual(result.status, AgentStatus.SUCCESS)


class TestQCAgent(unittest.TestCase):
    """Test quality control agent."""

    def setUp(self):
        """Set up test QC agent."""
        self.temp_dir = TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "audit.log"
        self.audit_logger = AuditLogger(log_path=self.log_path)
        self.agent = QualityControlAgent(
            audit_logger=self.audit_logger,
        )

    def tearDown(self):
        """Clean up."""
        self.temp_dir.cleanup()

    def test_ood_check_normal(self):
        """Test OOD detection on normal data."""
        trace_id = create_trace_id()
        # Normal data: standard normal distribution
        normal_data = np.random.randn(224, 224)

        result = self.agent.check_ood(
            trace_id=trace_id,
            pixel_array=normal_data,
            ood_threshold=2.5,
        )

        self.assertIn(result.status.value, [AgentStatus.SUCCESS.value, AgentStatus.OOD_DETECTED.value])

    def test_ood_check_anomaly(self):
        """Test OOD detection on anomalous data."""
        trace_id = create_trace_id()
        # Anomalous data: very different distribution
        anomalous_data = np.ones((224, 224)) * 100

        result = self.agent.check_ood(
            trace_id=trace_id,
            pixel_array=anomalous_data,
            ood_threshold=1.0,
        )

        # Should likely be detected as OOD
        self.assertIsNotNone(result.details.get("is_ood"))


class TestModelMetadata(unittest.TestCase):
    """Test model metadata."""

    def test_metadata_creation(self):
        """Test metadata object creation."""
        metadata = ModelMetadata(
            model_name="test-model",
            model_version="1.0.0",
            model_type="classification",
            architecture="ViT",
        )
        self.assertEqual(metadata.model_name, "test-model")
        self.assertEqual(metadata.model_version, "1.0.0")

    def test_metadata_serialization(self):
        """Test metadata serialization."""
        metadata = ModelMetadata(
            model_name="test-model",
            model_version="1.0.0",
            model_type="classification",
            architecture="ViT",
        )
        metadata_dict = metadata.to_dict()
        self.assertIsInstance(metadata_dict, dict)

        metadata_json = metadata.to_json()
        self.assertIsInstance(metadata_json, str)


if __name__ == "__main__":
    unittest.main()
