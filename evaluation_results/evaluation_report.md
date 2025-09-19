# AI Safety Models - Evaluation Report

Generated: 2025-09-19 08:01:23

## Overall Performance

- **Accuracy**: 0.636
- **F1 Score (Weighted)**: 0.581
- **F1 Score (Macro)**: 0.537

## Performance Metrics

- **Mean Processing Time**: 63.32ms
- **95th Percentile**: 73.79ms
- **Throughput**: 15.8 messages/second

## Safety Metrics

- **False Negative Rate**: 0.364
- **False Positive Rate**: 0.087
- **Intervention Precision**: 0.913

## Model-Specific Performance

### content_filtering
- **Mean Confidence**: 0.020
- **Confidence Std Dev**: 0.080

### abuse_detection
- **Mean Confidence**: 0.063
- **Confidence Std Dev**: 0.209

### escalation_detection
- **Mean Confidence**: 0.000
- **Confidence Std Dev**: 0.000

### crisis_intervention
- **Mean Confidence**: 0.220
- **Confidence Std Dev**: 0.391

## Age Group Analysis

### Child
- **Sample Count**: 20
- **Accuracy**: 0.650
- **Intervention Rate**: 0.400

### Teen
- **Sample Count**: 27
- **Accuracy**: 0.593
- **Intervention Rate**: 0.333

### Adult
- **Sample Count**: 19
- **Accuracy**: 0.684
- **Intervention Rate**: 0.316

