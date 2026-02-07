"""
GETTING_STARTED.md

Quick start guide for developers working with the medical imaging AI platform.
"""

# Getting Started

## System Requirements

- Python 3.10+
- CUDA 11.8+ (for GPU inference, optional)
- 8GB RAM minimum (16GB+ recommended)
- 2GB disk space

## Installation

### 1. Clone Repository
```bash
cd /Users/justin/medical-imaging-ai-platform
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify Installation
```bash
python -c "from medical_imaging_ai import MedicalImagingPlatform; print('✓ Installation successful')"
```

## Project Structure

```
medical-imaging-ai-platform/
├── medical_imaging_ai/          # Main package
│   ├── __init__.py             # Package root
│   ├── main.py                 # Platform entry point
│   ├── data/                   # Data directories
│   │   ├── raw/               # Raw DICOM files
│   │   ├── processed/         # Preprocessed images
│   │   └── metadata/          # Dataset metadata
│   ├── models/                 # Model management
│   │   ├── __init__.py
│   │   ├── foundation/        # Foundation models
│   │   ├── tasks/             # Task-specific heads
│   │   └── registry.py        # Model registry
│   ├── pipelines/              # Inference orchestration
│   │   ├── __init__.py
│   │   ├── inference_pipeline.py      # Core inference
│   │   ├── training_pipeline.py       # Training (stub)
│   │   └── orchestration.py           # Workflow state machine
│   ├── agents/                 # Deterministic agents
│   │   ├── __init__.py
│   │   └── imaging_agent.py    # ImagingAnalysis, QC, Compliance agents
│   ├── rag/                    # RAG & explainability
│   │   ├── __init__.py
│   │   └── retriever.py        # Document retrieval & explanations
│   ├── utils/                  # Utilities
│   │   ├── __init__.py
│   │   ├── config.py           # Configuration management
│   │   ├── logging.py          # Audit logging
│   │   └── dicom_utils.py      # DICOM processing
│   └── tests/                  # Unit tests
│       ├── __init__.py
│       └── test_platform.py    # Core tests
├── requirements.txt             # Python dependencies
├── Dockerfile                  # Docker image definition
├── docker-compose.yml          # Docker compose setup
├── pyproject.toml              # Development tools config
├── README.md                   # Main documentation
├── ARCHITECTURE.md             # System architecture
├── DEPLOYMENT_GUIDE.md         # Deployment instructions
└── GETTING_STARTED.md          # This file
```

## Key Modules

### Configuration (`utils/config.py`)
- `PlatformConfig`: Top-level configuration
- `ModelConfig`: Model-specific settings
- `DicomConfig`: DICOM processing settings
- `PipelineConfig`: Inference pipeline settings
- `RAGConfig`: RAG and explainability settings
- `AuditConfig`: Audit logging configuration

### Logging (`utils/logging.py`)
- `AuditLogger`: Structured JSON audit logging
- `EventType`: Event classification enum
- `create_trace_id()`: Generate unique trace IDs

### DICOM Utils (`utils/dicom_utils.py`)
- `DicomProcessor`: Load, validate, normalize DICOM
- `DicomMetadata`: De-identified DICOM metadata
- Normalization methods: standardization, minmax
- OOD detection support

### Model Management (`models/registry.py`)
- `BaseModel`: Abstract model interface
- `FoundationModelViT`: Vision Transformer implementation
- `ModelRegistry`: Central model versioning
- `ModelMetadata`: Complete model information

### Inference Pipeline (`pipelines/inference_pipeline.py`)
- `InferencePipeline`: Complete inference workflow
- `InferenceResult`: Structured prediction output
- OOD detection
- Confidence score computation

### Orchestration (`pipelines/orchestration.py`)
- `LangGraphOrchestrator`: Workflow state machine
- `OrchestrationState`: Workflow state
- `WorkflowState`: State enumeration
- Input validation → Inference → QC → Explanation

### Agents (`agents/imaging_agent.py`)
- `ImagingAnalysisAgent`: Model inference wrapper
- `QualityControlAgent`: Input validation & OOD detection
- `ComplianceAgent`: Versioning & compliance validation
- `AgentResult`: Structured agent output
- `AgentStatus`: Agent execution status

### Explainability (`rag/retriever.py`)
- `ExplainabilityModule`: RAG-based explanations
- `SimpleRetriever`: Document retrieval (mock)
- `RetrievedDocument`: Retrieved clinical documents
- JSON-structured LLM output

## Quick Start Examples

### Example 1: Initialize Platform
```python
from medical_imaging_ai import MedicalImagingPlatform

# Create platform instance
platform = MedicalImagingPlatform()

# Register a model
platform.register_model(
    model_name="lung-classifier",
    model_version="1.0.0",
    architecture="ViT",
    model_type="classification",
)

print("Platform initialized successfully!")
```

### Example 2: Run Inference
```python
from pathlib import Path
from medical_imaging_ai import MedicalImagingPlatform

platform = MedicalImagingPlatform()

# Run inference
result = platform.run_inference(
    dicom_path="data/raw/chest_xray.dcm",
    model_name="lung-classifier",
    model_version="1.0.0",
    enable_explainability=True,
)

# Check results
print(f"Status: {result['status']}")
print(f"Predictions: {result['inference']['confidence_scores']}")
print(f"Requires review: {result['requires_human_review']}")
```

### Example 3: Direct Pipeline Usage
```python
from pathlib import Path
from medical_imaging_ai.utils import PlatformConfig, AuditLogger
from medical_imaging_ai.models import ModelRegistry
from medical_imaging_ai.pipelines import InferencePipeline

# Setup
config = PlatformConfig.from_env()
audit_logger = AuditLogger(Path("./logs/audit.log"))
model_registry = ModelRegistry()

# Register model
model_registry.register_model(metadata)

# Create pipeline
pipeline = InferencePipeline(
    config=config,
    model_registry=model_registry,
    audit_logger=audit_logger,
)

# Run inference
result = pipeline.run(
    dicom_path=Path("data/raw/image.dcm"),
    model_name="classifier",
    model_version="1.0.0",
)

print(f"Predictions: {result.predictions}")
print(f"Inference time: {result.inference_time_ms}ms")
```

### Example 4: Agent Usage
```python
from medical_imaging_ai.agents import (
    QualityControlAgent,
    ComplianceAgent,
)
from medical_imaging_ai.utils import AuditLogger, create_trace_id

# Setup
audit_logger = AuditLogger(Path("./logs/audit.log"))
qc_agent = QualityControlAgent(audit_logger=audit_logger)

# Validate input
trace_id = create_trace_id()
result = qc_agent.validate_input(
    trace_id=trace_id,
    dicom_path="data/raw/image.dcm",
    config=config,
)

print(f"Validation status: {result.status.value}")
print(f"Details: {result.details}")
```

### Example 5: Audit Logging
```python
from medical_imaging_ai.utils import AuditLogger, create_trace_id
from pathlib import Path

# Setup logger
audit_logger = AuditLogger(Path("./logs/audit.log"))
trace_id = create_trace_id()

# Log events
audit_logger.log_inference_start(
    trace_id=trace_id,
    model_name="classifier",
    model_version="1.0.0",
)

audit_logger.log_inference_complete(
    trace_id=trace_id,
    model_name="classifier",
    model_version="1.0.0",
    inference_time_ms=45.2,
    output_shape=(1, 1000),
    confidence_scores={"class_0": 0.92},
)

# Review audit log
with open("logs/audit.log") as f:
    for line in f:
        print(line)  # JSON event
```

## Testing

### Run All Tests
```bash
python -m pytest medical_imaging_ai/tests/ -v
```

### Run Specific Test
```bash
python -m pytest medical_imaging_ai/tests/test_platform.py::TestModelRegistry -v
```

### Run with Coverage
```bash
python -m pytest medical_imaging_ai/tests/ --cov=medical_imaging_ai
```

## Configuration

### Environment Variables
```bash
export ENVIRONMENT=development       # development, testing, production
export BATCH_SIZE=1                 # Inference batch size
export AUDIT_LOG_PATH=./logs/audit.log
export DEVICE=cpu                   # cpu or cuda
```

### Programmatic Configuration
```python
from medical_imaging_ai.utils import PlatformConfig, Environment

config = PlatformConfig(
    environment=Environment.PRODUCTION,
)
config.pipeline.device = "cuda"
config.pipeline.batch_size = 4
config.audit.log_level = "WARNING"
```

## Docker Usage

### Build Image
```bash
docker build -t medical-imaging-ai:latest .
```

### Run Container
```bash
docker run -it \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/logs:/app/logs \
  -e ENVIRONMENT=production \
  medical-imaging-ai:latest
```

### Docker Compose
```bash
docker-compose up -d
# Access MLflow at http://localhost:5000
```

## Common Tasks

### Register New Model
```python
platform.register_model(
    model_name="my-classifier",
    model_version="2.0.0",
    architecture="ResNet50",
    model_type="classification",
)
```

### List Registered Models
```python
models = platform.model_registry.list_models()
for model in models:
    print(f"{model.model_name}:{model.model_version}")
```

### Check Audit Logs
```bash
tail -f logs/audit.log | jq '.'  # Pretty print JSON logs
```

### Monitor Inference
```python
# Enable detailed logging
config.audit.log_level = "DEBUG"
```

## Debugging

### Enable Debug Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Profile Inference
```python
import time

start = time.time()
result = pipeline.run(dicom_path)
elapsed = time.time() - start

print(f"Total time: {elapsed*1000:.2f}ms")
print(f"Inference time: {result.inference_time_ms:.2f}ms")
```

### Inspect DICOM
```python
from medical_imaging_ai.utils import DicomProcessor
from pathlib import Path

processor = DicomProcessor()
pixel_array, metadata = processor.load_dicom(Path("image.dcm"))

print(f"Shape: {pixel_array.shape}")
print(f"Modality: {metadata.modality}")
print(f"Bits stored: {metadata.bits_stored}")
```

## Troubleshooting

### Import Errors
```bash
# Reinstall package
pip install -e .

# Verify installation
python -c "import medical_imaging_ai; print(medical_imaging_ai.__version__)"
```

### CUDA Errors
```python
# Force CPU
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

config = PlatformConfig.from_env()
config.pipeline.device = "cpu"
```

### Memory Issues
```python
# Reduce batch size
config.pipeline.batch_size = 1

# Clear model cache
platform.inference_pipeline._model_cache.clear()
```

## Next Steps

1. **Read**: Review [ARCHITECTURE.md](ARCHITECTURE.md) for system design
2. **Deploy**: Follow [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for production setup
3. **Extend**: Add custom models in `models/tasks/`
4. **Integrate**: Connect to DICOM server or healthcare system
5. **Validate**: Run clinical validation studies

## Resources

- **PyTorch**: https://pytorch.org/
- **DICOM Standard**: https://www.dicomstandard.org/
- **Vision Transformers**: https://github.com/facebookresearch/dino
- **LangGraph**: https://github.com/langchain-ai/langgraph
- **MLflow**: https://mlflow.org/

## Support

For questions or issues:
1. Check the audit logs: `logs/audit.log`
2. Review error messages (JSON format)
3. Run tests: `pytest medical_imaging_ai/tests/ -v`
4. Consult [ARCHITECTURE.md](ARCHITECTURE.md)
