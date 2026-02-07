# Medical Imaging AI Platform

Production-grade medical imaging AI system for regulated healthcare environments.

## Overview

A clinically safe, auditable, and modular medical imaging AI platform built on deterministic inference with optional LLM-based orchestration and explainability.

**Key Principles:**
- ✅ Core inference is **deterministic and explainable**
- ✅ **Clinically auditable** with complete trace logging
- ✅ LLMs used only for **orchestration and advisory explanations** (not diagnosis)
- ✅ **Production-ready** architecture suitable for healthcare deployment
- ✅ De-identified, HIPAA-aware data handling

## Architecture

```
medical_imaging_ai/
├── data/                           # Data management
│   ├── raw/                       # Raw DICOM files
│   ├── processed/                 # Preprocessed images
│   └── metadata/                  # Dataset metadata
├── models/                         # Model management
│   ├── foundation/                # Foundation models (ViT, etc.)
│   ├── tasks/                     # Task-specific heads
│   └── registry.py                # Model versioning & registry
├── pipelines/                      # Inference & orchestration
│   ├── inference_pipeline.py       # Deterministic inference
│   ├── training_pipeline.py        # Training (future)
│   └── orchestration.py            # LangGraph-based workflow
├── agents/                         # Deterministic agents
│   ├── imaging_agent.py           # Inference wrapper
│   ├── qc_agent.py                # Quality control
│   └── compliance_agent.py         # Compliance validation
├── rag/                            # RAG & explainability
│   ├── retriever.py               # Document retrieval
│   └── prompts.py                 # LLM prompts (future)
├── utils/                          # Utilities
│   ├── config.py                  # Configuration management
│   ├── logging.py                 # Audit logging
│   └── dicom_utils.py             # DICOM processing
├── tests/                          # Unit tests
├── main.py                         # Platform entry point
└── requirements.txt                # Dependencies
```

## Components

### 1. Core Inference Pipeline
- **Deterministic model inference** using PyTorch
- **Vision Transformer (ViT)** foundation model abstraction
- **DICOM loading and preprocessing** with normalization
- **Out-of-distribution (OOD) detection** for anomaly flagging
- Complete **inference time tracking**

### 2. Model Management
- **Model Registry** with versioning and metadata
- **Model versioning** for reproducibility and audit
- **Dataset versioning** for data lineage tracking
- **Integrity verification** via file hashing

### 3. Orchestration Layer (LangGraph-based)
- **Workflow state machine** for deterministic orchestration
- **Input validation** → **Inference** → **QC Checks** → **OOD Detection** → **Explanation**
- **Human-in-the-loop** workflow for flagged cases
- **No LLM-based diagnostics** — LLMs are advisory only

### 4. Agents (Deterministic)
- **ImagingAnalysisAgent**: Wraps model inference
- **QualityControlAgent**: Validates input and detects OOD
- **ComplianceAgent**: Validates model/data versions and registry

### 5. Explainability & RAG
- **Simple document retriever** for clinical guidelines
- **Structured LLM output** (JSON-based)
- **Advisory explanations only** — no diagnostic claims
- **Clinical context augmentation** via retrieved documents

### 6. Audit & Compliance
- **Complete audit logging** with structured JSON events
- **Trace IDs** for end-to-end inference tracking
- **De-identification** of patient IDs
- **Regulatory-ready** logging for compliance

## Quick Start

### Installation

```bash
cd medical-imaging-ai-platform
pip install -r requirements.txt
```

### Basic Usage

```python
from medical_imaging_ai import MedicalImagingPlatform
from pathlib import Path

# Initialize platform
platform = MedicalImagingPlatform()

# Register a model
platform.register_model(
    model_name="brain-classifier",
    model_version="1.0.0",
    architecture="ViT",
    model_type="classification",
)

# Run inference
result = platform.run_inference(
    dicom_path="path/to/image.dcm",
    model_name="brain-classifier",
    model_version="1.0.0",
    enable_explainability=True,
)

# Access results
print(f"Predictions: {result['inference']['confidence_scores']}")
print(f"Requires review: {result['requires_human_review']}")
print(f"Explanation: {result['explanation']['summary']}")
```

### Running Tests

```bash
python -m pytest medical_imaging_ai/tests/test_platform.py -v
```

### Running Main Demo

```bash
python medical_imaging_ai/main.py
```

## Configuration

Platform configuration via environment variables:

```bash
export ENVIRONMENT=production  # development, testing, production
export BATCH_SIZE=1
export AUDIT_LOG_PATH=./logs/audit.log
```

Or programmatically:

```python
from medical_imaging_ai.utils import PlatformConfig, Environment

config = PlatformConfig(
    environment=Environment.PRODUCTION,
)
```

## Data Flow

```
DICOM Input
    ↓
[Input Validation] ← Compliance checks
    ↓
[Load & Preprocess] ← DICOM utils
    ↓
[OOD Detection] ← QC Agent
    ↓
[Model Inference] ← Deterministic forward pass
    ↓
[QC Checks] ← Model outputs validation
    ↓
[Explanation Generation] ← RAG + LLM (advisory)
    ↓
[Audit Logging] ← Complete trace
    ↓
Human Review (if flagged)
    ↓
Clinical Output
```

## Key Features

### Deterministic Inference
- Fixed random seeds for reproducibility
- No stochastic operations in inference
- Complete model versioning
- Audit trail of all predictions

### Clinical Safety
- **OOD Detection**: Flags anomalous inputs
- **QC Checks**: Validates inference integrity
- **Human Review**: Automatic flagging for expert review
- **De-identification**: Patient IDs hashed, PHI handling compliant

### Regulatory Compliance
- **HIPAA-aware**: Data de-identification support
- **Audit logging**: Structured JSON logs for compliance
- **Model versioning**: Complete model lineage
- **Data versioning**: Dataset tracking
- **Explainability**: Advisory explanations via RAG

### Production Ready
- Type hints throughout
- Comprehensive error handling
- Structured logging
- Unit tests
- Docker-ready structure
- MLOps integration (MLflow)

## Important: AI Output Usage

**⚠️ Clinical Validation Required**

This platform is designed for **decision support only**:
- AI output is **advisory** and **not diagnostic**
- All clinical decisions require **licensed physician review**
- Explanations are generated via **RAG + LLM** but remain advisory
- System is designed for **human-in-the-loop** workflows

## Future Enhancements

- [ ] Full LangGraph integration
- [ ] Real LLM integration (OpenAI, Anthropic)
- [ ] Vector database for RAG (Chroma, Pinecone)
- [ ] Training pipeline
- [ ] REST API layer (FastAPI)
- [ ] Advanced OOD detection (Mahalanobis, energy-based)
- [ ] Multi-task learning (classification + segmentation)
- [ ] Federated learning support
- [ ] Model distillation for edge deployment

## Dependencies

- **PyTorch**: Core ML framework
- **NumPy/SciPy**: Numerical computing
- **pydicom**: DICOM file handling
- **MLflow**: Experiment tracking
- **Pydantic**: Configuration management
- **pytest**: Testing framework

## License

Proprietary - Medical Imaging AI Platform

## Contact

For questions on implementation, clinical deployment, or customization, contact the Medical AI Team.
