"""
DEPLOYMENT_GUIDE.md

Guide for deploying the medical imaging AI platform in healthcare environments.
"""

# Deployment Guide

## Pre-Deployment Checklist

### Compliance & Validation
- [ ] Model validation by clinical validation team
- [ ] Data de-identification verification
- [ ] HIPAA compliance audit completed
- [ ] Audit logging tested and verified
- [ ] Model versioning documented
- [ ] Training data documentation complete
- [ ] Validation study results approved

### Infrastructure
- [ ] DICOM server connectivity tested
- [ ] Database connectivity verified
- [ ] Audit log storage configured
- [ ] Backup procedures in place
- [ ] Disaster recovery plan documented

### Security
- [ ] HTTPS/TLS configured for all endpoints
- [ ] API authentication implemented
- [ ] Rate limiting configured
- [ ] Input validation hardened
- [ ] Sensitive data masking verified

## Docker Deployment

### Build Image
```bash
docker build -t medical-imaging-ai:1.0.0 .
```

### Run Container
```bash
docker run -d \
  --name medical-ai \
  -v /data:/app/data \
  -v /logs:/app/logs \
  -e ENVIRONMENT=production \
  medical-imaging-ai:1.0.0
```

### Docker Compose (with MLflow)
```bash
docker-compose up -d
```

## Kubernetes Deployment

### Prerequisites
- Kubernetes cluster (1.24+)
- kubectl configured
- Persistent volumes for data/logs

### Example Deployment
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: medical-imaging-ai
spec:
  replicas: 2
  selector:
    matchLabels:
      app: medical-imaging-ai
  template:
    metadata:
      labels:
        app: medical-imaging-ai
    spec:
      containers:
      - name: medical-ai
        image: medical-imaging-ai:1.0.0
        env:
        - name: ENVIRONMENT
          value: "production"
        - name: AUDIT_LOG_PATH
          value: "/app/logs/audit.log"
        volumeMounts:
        - name: data
          mountPath: /app/data
        - name: logs
          mountPath: /app/logs
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
          limits:
            memory: "8Gi"
            cpu: "4"
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: medical-ai-data
      - name: logs
        persistentVolumeClaim:
          claimName: medical-ai-logs
```

## Monitoring & Alerting

### Audit Log Monitoring
```python
# Monitor audit logs for anomalies
import json
from pathlib import Path

audit_log = Path("/app/logs/audit.log")
with open(audit_log) as f:
    for line in f:
        event = json.loads(line)
        if event['event_type'] == 'inference_failed':
            # Alert on inference failures
            alert_ops_team(event)
```

### MLflow Monitoring
- Access MLflow at http://localhost:5000
- Track experiment metrics
- Compare model versions
- Monitor inference performance

### Key Metrics to Monitor
- Inference success rate (target: >99.5%)
- Average inference time
- OOD detection rate
- Human review rate
- Model drift indicators

## Database Schema (Future)

For persistent storage of audit logs and model metadata:

```sql
CREATE TABLE inference_logs (
  trace_id UUID PRIMARY KEY,
  timestamp TIMESTAMP NOT NULL,
  model_name VARCHAR(255) NOT NULL,
  model_version VARCHAR(50) NOT NULL,
  patient_id_hash VARCHAR(255),
  prediction JSON,
  inference_time_ms FLOAT,
  ood_score FLOAT,
  human_review_required BOOLEAN,
  created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_timestamp ON inference_logs(timestamp);
CREATE INDEX idx_model ON inference_logs(model_name, model_version);
```

## Scaling Considerations

### Single Node Scaling
- Increase batch size gradually
- Monitor GPU memory utilization
- Profile inference performance

### Multi-Node Scaling
- Load balance across inference nodes
- Centralize audit logging
- Share model registry
- Consistent environment variables

### Model Serving (Future)
- Consider TorchServe or Triton Inference Server
- Implement model versioning in serving layer
- Use canary deployments for model updates

## Troubleshooting

### Common Issues

**High inference latency**
- Check GPU utilization: `nvidia-smi`
- Profile model: `torch.profiler`
- Verify batch size is appropriate
- Check system load: `top`, `iostat`

**OOD false positives**
- Review OOD threshold (default: 2.5)
- Analyze OOD score distribution
- Consider model fine-tuning on harder examples

**Audit log growth**
- Implement log rotation
- Archive old logs to cold storage
- Monitor disk utilization

**Model inference failures**
- Check DICOM file format
- Verify preprocessing pipeline
- Review model weights file
- Check memory availability

## Rollback Procedures

### Rolling Back Model Version
```bash
# Update configuration to use previous version
MODEL_VERSION=0.9.0

# Restart service
docker-compose restart medical-imaging-ai
```

### Data Backup
```bash
# Backup audit logs regularly
tar -czf audit_logs_$(date +%Y%m%d).tar.gz logs/

# Backup model registry
tar -czf model_registry_$(date +%Y%m%d).tar.gz models/registry/
```

## Post-Deployment Validation

### Smoke Tests
```bash
# Verify service is running
curl http://localhost:8000/health

# Test inference endpoint
curl -X POST http://localhost:8000/infer \
  -F "dicom=@test.dcm" \
  -F "model_name=brain-classifier" \
  -F "model_version=1.0.0"
```

### Performance Baseline
- Establish baseline inference latency
- Document memory/CPU usage
- Create performance alerting thresholds

### Compliance Audit
- Verify audit logging is working
- Check de-identification is functioning
- Validate model versioning
- Confirm trace ID tracking

## Support & Escalation

For production issues:
1. Check audit logs: `tail -f logs/audit.log`
2. Verify model registry: `models/registry/models.json`
3. Contact medical AI team
4. Engage clinical validation team if needed

## Maintenance Schedule

- **Daily**: Monitor audit logs, check system health
- **Weekly**: Review inference metrics, validate OOD detections
- **Monthly**: Audit compliance, review human review cases
- **Quarterly**: Performance tuning, model evaluation
- **Annually**: Comprehensive clinical validation study
