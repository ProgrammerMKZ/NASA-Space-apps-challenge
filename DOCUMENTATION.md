# Exoplanet Detection AI - Technical Documentation

## Overview

This system implements an advanced machine learning pipeline for automated exoplanet detection using NASA's open-source datasets from the Kepler, K2, and TESS missions. The system combines multiple ML algorithms in an ensemble approach to achieve high accuracy in classifying astronomical objects as confirmed exoplanets, planetary candidates, or false positives.

## Architecture

### Core Components

1. **Data Processing Pipeline** (`models/data_processor.py`)

   - Handles loading and preprocessing of NASA datasets
   - Feature engineering and selection
   - Missing value imputation
   - Data scaling and normalization

2. **Ensemble Model** (`models/ensemble_model.py`)

   - Combines multiple ML algorithms (Random Forest, XGBoost, LightGBM, etc.)
   - Weighted voting based on cross-validation performance
   - Handles class imbalance with SMOTE
   - Feature importance analysis

3. **Web Interface** (`web/`)

   - Flask-based REST API
   - Interactive HTML interface with Bootstrap
   - Real-time predictions and batch analysis
   - Visualization with Plotly

4. **Training Pipeline** (`scripts/train_models.py`)
   - Automated model training workflow
   - Performance evaluation and visualization
   - Model persistence and versioning

## Datasets Supported

### Kepler Objects of Interest (KOI)

- **Source**: NASA Exoplanet Archive
- **Records**: ~10,000+ objects
- **Target Column**: `koi_disposition`
- **Key Features**:
  - `koi_period`: Orbital period (days)
  - `koi_duration`: Transit duration (hours)
  - `koi_depth`: Transit depth (ppm)
  - `koi_prad`: Planetary radius (Earth radii)
  - `koi_teq`: Equilibrium temperature (K)

### TESS Objects of Interest (TOI)

- **Source**: NASA Exoplanet Archive
- **Records**: ~5,000+ objects
- **Target Column**: `tfopwg_disp`
- **Key Features**:
  - `pl_orbper`: Orbital period (days)
  - `pl_trandur`: Transit duration (hours)
  - `pl_trandep`: Transit depth (ppm)
  - `pl_rade`: Planetary radius (Earth radii)
  - `pl_teq`: Equilibrium temperature (K)

### K2 Planets and Candidates

- **Source**: NASA Exoplanet Archive
- **Records**: ~1,000+ objects
- **Target Column**: `pl_disposition`
- **Key Features**: Similar to TESS dataset

## Machine Learning Pipeline

### 1. Data Preprocessing

```python
# Feature Engineering
- Ratio calculations (period/duration, depth/radius)
- Log transformations for skewed distributions
- Missing value imputation (median strategy)
- Outlier detection and handling

# Feature Selection
- SelectKBest with f_classif scoring
- Top 20 most informative features
- Correlation analysis for redundancy removal
```

### 2. Model Architecture

The ensemble combines multiple algorithms:

- **Random Forest**: Robust to overfitting, handles mixed data types
- **XGBoost**: Gradient boosting with advanced regularization
- **LightGBM**: Fast gradient boosting with categorical support
- **Gradient Boosting**: Traditional boosting approach
- **Logistic Regression**: Linear baseline model
- **SVM** (optional): For smaller datasets

### 3. Class Imbalance Handling

- **SMOTE**: Synthetic minority oversampling
- **Class Weights**: Balanced weighting in algorithms
- **Stratified Sampling**: Maintains class distribution in splits

### 4. Model Evaluation

```python
# Metrics Used
- Accuracy: Overall classification performance
- Precision/Recall: Per-class performance
- F1-Score: Harmonic mean of precision/recall
- Confusion Matrix: Detailed classification breakdown
- Cross-Validation: 5-fold stratified CV
```

## API Endpoints

### GET `/api/models`

Returns available models and their statistics.

**Response:**

```json
{
  "models": ["kepler", "tess", "k2"],
  "stats": {
    "kepler": {
      "n_models": 5,
      "model_types": ["random_forest", "xgboost", "lightgbm"],
      "weights": { "random_forest": 0.3, "xgboost": 0.4, "lightgbm": 0.3 }
    }
  }
}
```

### POST `/api/predict`

Single object prediction.

**Request:**

```json
{
  "model": "kepler",
  "features": {
    "koi_period": 365.25,
    "koi_duration": 6.5,
    "koi_depth": 1000,
    "koi_prad": 1.0,
    "koi_teq": 288
  }
}
```

**Response:**

```json
{
  "prediction": 1,
  "prediction_label": "CANDIDATE",
  "probabilities": {
    "FALSE_POSITIVE": 0.2,
    "CANDIDATE": 0.6,
    "CONFIRMED": 0.2
  },
  "confidence": 0.6
}
```

### POST `/api/batch_predict`

Batch prediction from CSV upload.

**Request:** Multipart form with CSV file and model selection.

**Response:**

```json
{
  "results": [
    {
      "row": 0,
      "prediction": 1,
      "prediction_label": "CANDIDATE",
      "confidence": 0.75,
      "probabilities": {...}
    }
  ],
  "summary": {
    "total_samples": 100,
    "predictions_by_class": {
      "CONFIRMED": 25,
      "CANDIDATE": 50,
      "FALSE_POSITIVE": 25
    }
  }
}
```

## Performance Optimization

### Feature Engineering

- **Ratio Features**: Period/duration ratios often more informative than individual values
- **Log Transforms**: Handle skewed distributions in astronomical data
- **Interaction Terms**: Capture non-linear relationships

### Model Optimization

- **Hyperparameter Tuning**: Grid search for optimal parameters
- **Early Stopping**: Prevent overfitting in boosting algorithms
- **Feature Selection**: Reduce dimensionality and noise

### Computational Efficiency

- **Parallel Processing**: Multi-core training with `n_jobs=-1`
- **Memory Optimization**: Efficient data structures and batch processing
- **Model Caching**: Persistent model storage with joblib

## Deployment Considerations

### Scalability

- **Horizontal Scaling**: Multiple Flask instances behind load balancer
- **Database Integration**: Store predictions and user data
- **Caching**: Redis for frequent predictions

### Monitoring

- **Model Drift**: Monitor prediction distributions over time
- **Performance Metrics**: Track accuracy and response times
- **Error Logging**: Comprehensive error tracking and alerting

### Security

- **Input Validation**: Sanitize all user inputs
- **Rate Limiting**: Prevent API abuse
- **Authentication**: User management for production use

## Research Applications

### For Researchers

- **Automated Screening**: Process large datasets efficiently
- **Feature Analysis**: Understand important characteristics
- **Comparative Studies**: Compare different mission datasets

### For Educators

- **Interactive Learning**: Hands-on exoplanet discovery
- **Data Visualization**: Understand astronomical data patterns
- **Scientific Method**: Hypothesis testing with real data

## Future Enhancements

### Advanced ML Techniques

- **Deep Learning**: Neural networks for complex pattern recognition
- **Time Series Analysis**: Incorporate light curve data
- **Transfer Learning**: Leverage pre-trained astronomical models

### Data Integration

- **Multi-Mission Fusion**: Combine data from multiple sources
- **External Catalogs**: Integrate with other astronomical databases
- **Real-Time Processing**: Handle streaming data from active missions

### User Experience

- **Mobile Interface**: Responsive design for mobile devices
- **Collaborative Features**: Share and discuss findings
- **Advanced Visualizations**: 3D plots and interactive charts

## Troubleshooting

### Common Issues

1. **Model Loading Errors**

   - Ensure models are trained: `python scripts/train_models.py`
   - Check file permissions in `models/trained/`

2. **Dataset Download Failures**

   - Verify internet connection
   - Check NASA Exoplanet Archive availability
   - Retry with `python scripts/download_data.py`

3. **Memory Issues**

   - Reduce batch size for large datasets
   - Use feature selection to reduce dimensionality
   - Consider using smaller ensemble models

4. **Poor Model Performance**
   - Check data quality and preprocessing
   - Verify target variable distribution
   - Consider additional feature engineering

### Performance Tuning

1. **Improve Accuracy**

   - Add more diverse algorithms to ensemble
   - Implement advanced feature engineering
   - Use hyperparameter optimization (Optuna)

2. **Reduce Training Time**

   - Use early stopping in boosting algorithms
   - Reduce cross-validation folds
   - Implement incremental learning

3. **Optimize Inference Speed**
   - Use model compression techniques
   - Implement feature caching
   - Consider simpler models for real-time use

## Contributing

### Development Setup

1. Fork the repository
2. Create virtual environment: `python -m venv venv`
3. Install dependencies: `pip install -r requirements.txt`
4. Run tests: `python -m pytest tests/`

### Code Standards

- Follow PEP 8 style guidelines
- Add docstrings to all functions
- Include unit tests for new features
- Update documentation for API changes

### Submission Guidelines

- Create feature branch: `git checkout -b feature-name`
- Commit with descriptive messages
- Submit pull request with detailed description
- Ensure all tests pass

## References

1. NASA Exoplanet Archive: https://exoplanetarchive.ipac.caltech.edu/
2. Kepler Mission: https://www.nasa.gov/kepler
3. TESS Mission: https://tess.mit.edu/
4. Scikit-learn Documentation: https://scikit-learn.org/
5. XGBoost Documentation: https://xgboost.readthedocs.io/
6. "Exoplanet Detection Using Machine Learning" - Various research papers
7. "Assessment of Ensemble-Based Machine Learning Algorithms for Exoplanet Identification"
