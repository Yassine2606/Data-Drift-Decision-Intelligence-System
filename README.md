# Data Drift & Decision Intelligence System

A production-grade ML monitoring platform that detects data distribution shifts, quantifies their impact on model performance, and generates actionable business recommendations.

## Overview

**Problem**: Production ML models degrade silently when data patterns change. Without monitoring, you won't know your model is failing until customers are affected.

**Solution**: This end-to-end system:
- ✓ Detects feature distribution drift using statistical tests (PSI, KS-test)
- ✓ Quantifies impact on model performance metrics
- ✓ Identifies root causes (which features drifted)
- ✓ Recommends actions (retrain now vs. monitor)

## Features

- **Data Validation**: Schema checks, missing value analysis, statistical sanity checks
- **Model Training**: Time-aware train/test splits, baseline Random Forest classifier
- **Drift Detection**: Population Stability Index (PSI) & Kolmogorov-Smirnov tests
- **Impact Analysis**: Performance monitoring across time windows, degradation detection
- **Executive Reporting**: Automated markdown reports with findings and recommendations

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline

Execute notebooks sequentially in Jupyter:

```bash
jupyter notebook notebooks/01_eda.ipynb                    # Explore data
jupyter notebook notebooks/02_feature_engineering.ipynb    # Prepare features
jupyter notebook notebooks/03_model_training.ipynb         # Train model
jupyter notebook notebooks/04_drift_detection.ipynb        # Detect drift
jupyter notebook notebooks/05_decision_recommendations.ipynb # Generate report
```

### 3. View Results

Final output: **`reports/drift_report.md`**

This comprehensive markdown report includes findings, recommendations, and visualizations.

## Project Structure

```
data-drift-intelligence/
├── LICENSE
├── README.md
├── requirements.txt
├── setup.py
│
├── data/
│   ├── external/              # External data sources
│   ├── interim/               # Intermediate transformed data
│   ├── processed/             # Final datasets & predictions
│   └── raw/                   # Original immutable data
│
├── models/                    # Trained models & metrics
│   ├── baseline_model.pkl
│   ├── baseline_metrics.txt
│   └── drift_detection_summary.txt
│
├── notebooks/                 # Jupyter analysis (run in order)
│   ├── 01_eda.ipynb                      # Data exploration & validation
│   ├── 02_feature_engineering.ipynb      # Feature creation & preprocessing
│   ├── 03_model_training.ipynb           # Model training & evaluation
│   ├── 04_drift_detection.ipynb          # Statistical drift analysis
│   └── 05_decision_recommendations.ipynb # Impact analysis & recommendations
│
├── reports/                   # Generated outputs
│   ├── drift_report.md        # Executive summary (main deliverable)
│   └── figures/               # Visualizations
│
└── src/                       # Reusable Python modules
    ├── __init__.py
    ├── data_validation.py     # Schema & quality checks
    ├── metrics.py             # Classification metrics
    ├── data/
    ├── drift/
    │   └── drift_detection.py # PSI & KS-test
    ├── features/
    ├── modeling/
    │   └── model.py           # TimeAwareModelTrainer
    ├── monitoring/
    │   └── impact_analysis.py # Performance monitoring
    └── visualization/
```

## Data Flow

```
Notebook 01 → Generate & validate synthetic data
    ↓
Notebook 02 → Engineer features & prepare splits
    ↓
Notebook 03 → Train model & establish baseline
    ↓
Notebook 04 → Detect drift using PSI & KS-tests
    ↓
Notebook 05 → Analyze impact & generate recommendations
    ↓
OUTPUT: reports/drift_report.md ✓
```

## Core Modules

### `src/data_validation.py`
- **SchemaValidator**: Type checking & schema enforcement
- **MissingValueAnalyzer**: Missing value pattern detection
- **StatisticalSanityChecker**: Outlier detection, range validation

### `src/drift/drift_detection.py`
- **PopulationStabilityIndex**: PSI computation (drift threshold: 0.25)
- **KolmogorovSmirnovTest**: KS-test for distribution comparison
- **DriftDetector**: Unified multi-feature drift detection API

### `src/modeling/model.py`
- **TimeAwareModelTrainer**: Random Forest with chronological train/test splits
- Feature importance extraction
- Model persistence (save/load)

### `src/monitoring/impact_analysis.py`
- **PerformanceMonitor**: Time window performance tracking
- Performance degradation detection
- Impact summarization

### `src/metrics.py`
- Classification metrics (accuracy, precision, recall, F1, ROC-AUC)
- Regression metrics
- Confusion matrix computation

## Usage Example

```python
from src.drift.drift_detection import DriftDetector
import pandas as pd

# Load baseline and current data
baseline_df = pd.read_csv('baseline.csv')
current_df = pd.read_csv('current.csv')

# Initialize detector
detector = DriftDetector(numeric_cols=['feature_1', 'feature_2'])

# Detect drift
results = detector.detect_drift(baseline_df, current_df)
summary = detector.summarize_drift(results)

print(f"Drifts detected: {summary['total_drifts_detected']}")
```

## Output: Drift Report

The final `drift_report.md` includes:
- **Executive Summary** - High-level findings & urgency
- **Drift Detection Results** - PSI & KS-test values per feature
- **Performance Impact** - Metrics by time window, degradation analysis
- **Business Impact** - Correlation between drift and performance
- **Recommendations** - Prioritized action items (HIGH/MEDIUM/LOW)
- **Monitoring Setup** - Alert thresholds, SLAs, automation

## Customization for Production

To use with real production data:

1. **Replace Notebook 01** data source with your production data
2. **Replace Notebook 03** model with your existing trained model
3. **Keep Notebooks 04-05** unchanged (model-agnostic drift detection)

## Key Thresholds

### PSI (Population Stability Index)
| Value | Interpretation |
|-------|---|
| < 0.10 | No drift |
| 0.10 - 0.25 | Small drift (monitor) |
| ≥ 0.25 | Significant drift (action required) |

### Performance Degradation
| Change | Action |
|--------|--------|
| > -2% | Monitor |
| -2% to -5% | Plan retraining |
| < -5% | Immediate retrain |

## Requirements

- Python 3.8+
- pandas >= 1.0
- numpy >= 1.18
- scikit-learn >= 0.24
- scipy >= 1.5
- matplotlib >= 3.0
- seaborn >= 0.11
- jupyter

See `requirements.txt` for exact versions.

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/data-drift-intelligence.git
cd data-drift-intelligence

# Install dependencies
pip install -r requirements.txt

# Install project in editable mode
pip install -e .
```

## Testing

```bash
# Verify imports
python -c "from src.drift.drift_detection import DriftDetector; print('✓ OK')"

# Run a single notebook
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb
```

## License

See [LICENSE](LICENSE) file.

## Author

**Farfa**  
Data Science & ML Engineering Portfolio Project

---

**Getting Started**: Run `jupyter notebook notebooks/01_eda.ipynb` and execute notebooks 01-05 sequentially. Final output: `reports/drift_report.md`
