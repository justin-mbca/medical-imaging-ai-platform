"""
ARCHITECTURE.md

Detailed system architecture and design decisions for the medical imaging AI platform.
"""

# System Architecture

## Design Principles

1. **Deterministic Inference**: All model inference is repeatable and auditable
2. **Clinical Safety**: Built-in checks for quality, OOD detection, human review
3. **Explainability**: RAG-based advisory explanations (not diagnostic)
4. **Compliance**: Complete audit trail, de-identification, versioning
5. **Modularity**: Independent components with clear interfaces

## Component Architecture

### 1. Inference Pipeline (`pipelines/inference_pipeline.py`)

**Responsibilities:**
- Load DICOM files
- Preprocess images (normalization, resizing)
- Run deterministic model inference
- Compute confidence scores
- Flag OOD/anomalous inputs

**Data Flow:**
```
DICOM → Load → Validate → Normalize → Resize → RGB Convert
                                                      ↓
Model Registry ← Load Model ← Compatibility Check ← Input Array
                                    ↓
                          Model Forward Pass → Predictions
                                    ↓
                          Confidence Scores ← Softmax
                                    ↓
                          OOD Detection
                                    ↓
                          InferenceResult
```

**Key Features:**
- Deterministic random seeding
- OOD score computation
- Inference time tracking
- Complete error handling
- Audit logging at each step

### 2. Model Registry (`models/registry.py`)

**Responsibilities:**
- Store and retrieve model metadata
- Track model versions
- Validate model compatibility
- Verify model integrity via hashing

**Data Structure:**
```json
{
  "model_name": "brain-classifier",
  "model_version": "1.0.0",
  "model_type": "classification",
  "architecture": "ViT",
  "input_shape": [3, 224, 224],
  "output_shape": [1000],
  "framework": "pytorch",
  "deterministic": true,
  "gdpr_compliant": true,
  "registered_at": "2024-01-15T10:30:00Z",
  "model_hash": "sha256_hash_first_16_chars",
  "training_dataset": "ImageNet",
  "training_dataset_version": "2023-v1"
}
```

### 3. Orchestration Layer (`pipelines/orchestration.py`)

**Responsibilities:**
- Manage inference workflow state machine
- Coordinate agents and validation steps
- Route to human review when needed
- Trigger explanation generation

**State Diagram:**
```
INPUT_VALIDATION
      ↓
  [PASS] → INFERENCE
      ↓
  [PASS] → QC_CHECK
      ↓
  [PASS] → OOD_DETECTION
      ├─ [OOD] → HUMAN_REVIEW
      │           ↓
      └─ [OK] ──→ EXPLANATION_GENERATION
                   ↓
                 COMPLETE

[FAIL] → FAILED
```

### 4. Agents (`agents/imaging_agent.py`)

#### ImagingAnalysisAgent
- Wraps inference pipeline
- Reports status: SUCCESS, OOD_DETECTED, REVIEW_REQUIRED
- Returns structured results

#### QualityControlAgent
- Validates input DICOM
- Performs OOD detection
- Checks image properties

#### ComplianceAgent
- Validates model registration
- Checks model version compatibility
- Validates dataset versions
- Logs compliance events

### 5. Explainability Module (`rag/retriever.py`)

**Responsibilities:**
- Retrieve clinical guidelines via document retrieval
- Build RAG-augmented prompts
- Generate structured JSON explanations via LLM
- Create audit reports

**RAG Pipeline:**
```
Query (model predictions)
      ↓
Document Retrieval (guidelines, literature)
      ↓
Prompt Construction (guidelines + predictions)
      ↓
LLM Call (OpenAI, Anthropic, etc.)
      ↓
JSON Parsing (structured output)
      ↓
Advisory Explanation
```

### 6. Audit Logging (`utils/logging.py`)

**Responsibilities:**
- Log all inference events
- Track data validation results
- Record OOD detections
- Monitor QC checks
- Document compliance checks

**Event Types:**
```python
INFERENCE_START
INFERENCE_COMPLETE
INFERENCE_FAILED
DATA_VALIDATION_PASS
DATA_VALIDATION_FAIL
OOD_DETECTED
QC_CHECK_PASS
QC_CHECK_FAIL
HUMAN_REVIEW_REQUESTED
COMPLIANCE_CHECK
```

**Log Format (JSON):**
```json
{
  "timestamp": "2024-01-15T10:30:00.123Z",
  "trace_id": "550e8400-e29b-41d4-a716-446655440000",
  "event_type": "inference_complete",
  "model_name": "brain-classifier",
  "model_version": "1.0.0",
  "inference_time_ms": 45.3,
  "confidence_scores": {"class_0": 0.92, "class_1": 0.08},
  "output_shape": [1, 1000]
}
```

## Data Governance

### De-Identification
```
Original Patient ID: "PAT-123456"
         ↓
Hash + Salt: "PAT-123456" + "medical_ai"
         ↓
SHA256: "a1b2c3d4e5f6g7h8..."
         ↓
Store First 16 Chars: "a1b2c3d4e5f6g7h8"
```

### Data Lineage
```
Raw DICOM
  ├─ Study ID (immutable)
  ├─ Series ID (immutable)
  └─ SOP Instance UID (immutable)
       ↓
Processed Image
  ├─ Normalization method
  ├─ Resize dimensions
  └─ RGB conversion
       ↓
Model Inference
  ├─ Model name: brain-classifier
  ├─ Model version: 1.0.0
  └─ Inference timestamp
       ↓
Audit Log
  └─ Complete trace for compliance
```

## Error Handling Strategy

### Input Validation Errors
- Catch early in pipeline
- Log specific validation failure reason
- Flag for human review
- Return error with actionable message

### Model Inference Errors
- Catch GPU OOM gracefully
- Log detailed error context
- Fallback to CPU if available
- Trigger human review

### System Errors
- Structured exception logging
- Include full stack trace in audit
- Alert operations team
- Graceful degradation

## Performance Optimization

### Inference Optimization
- Model caching (avoid reload per request)
- Batch inference support
- Gradient checkpointing for large models
- Mixed precision inference (future)

### Memory Management
- DICOM file streaming (for large files)
- Intermediate result garbage collection
- Model offloading to CPU (future)

### Latency Targets
- Single inference: <30ms (GPU), <100ms (CPU)
- E2E pipeline: <100ms (GPU), <200ms (CPU)
- OOD detection: <5ms
- Explanation generation: <500ms

## Security Considerations

### Input Sanitization
- Validate DICOM file format
- Prevent path traversal attacks
- Check file size limits

### Model Security
- Verify model file integrity (SHA256 hash)
- Prevent unauthorized model replacement
- Audit model access/modifications

### Data Security
- HTTPS/TLS for data transmission
- Encryption at rest for audit logs
- Access control on sensitive files
- Regular security audits

## Scalability

### Horizontal Scaling
```
Load Balancer
    ├─ GPU Node 1 (medical-ai-pod-1)
    ├─ GPU Node 2 (medical-ai-pod-2)
    └─ GPU Node N (medical-ai-pod-n)
         ↓
    Shared Model Registry (config volume)
         ↓
    Centralized Audit Logs (persistent volume)
```

### Vertical Scaling
- Increase batch size gradually
- Monitor GPU memory (goal: 80-90% utilization)
- Profile inference bottlenecks
- Adjust model architecture if needed

## Future Enhancements

### Multi-Task Learning
```python
# Single encoder, multiple task heads
encoder = ViT(...)
classification_head = ClassificationHead(...)
segmentation_head = SegmentationHead(...)
```

### Federated Learning
- Train without centralizing data
- Aggregate model updates
- Maintain privacy, improve performance

### Advanced OOD Detection
- Mahalanobis distance
- Energy-based scoring
- Ensemble methods

### Model Compression
- Knowledge distillation
- Quantization (INT8)
- Pruning for edge deployment

## Regulatory Alignment

### HIPAA Compliance
- ✅ De-identification (Safe Harbor method)
- ✅ Audit logging
- ✅ Access control (future)
- ✅ Encryption (future)

### FDA Guidelines (21 CFR Part 11)
- ✅ Audit trails with timestamps
- ✅ System validation
- ✅ Change control procedures
- ✅ User authentication (future)

### Clinical Validation (AAMI TIR57)
- ✅ Software documentation
- ✅ Testing procedures
- ✅ Performance metrics
- ✅ Risk management

## Testing Strategy

### Unit Tests
- Configuration management
- DICOM preprocessing
- Model registry operations
- Agent logic

### Integration Tests
- Full inference pipeline
- Orchestration workflow
- Agent coordination

### Performance Tests
- Inference latency benchmarks
- Memory profiling
- Batch processing efficiency

### Clinical Validation Tests
- Real DICOM dataset evaluation
- Comparison with gold-standard annotations
- Robustness to input variations
