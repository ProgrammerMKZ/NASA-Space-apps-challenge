# Exoplanet Detection AI/ML System

An intelligent system for automated exoplanet detection using NASA's open-source datasets from Kepler, K2, and TESS missions.

## Features

- **Multi-Mission Support**: Works with Kepler, K2, and TESS datasets
- **Advanced ML Pipeline**: Ensemble models with preprocessing optimization
- **Interactive Web Interface**: User-friendly interface for researchers and novices
- **Real-time Analysis**: Upload new data for instant classification
- **Model Statistics**: Live accuracy metrics and performance monitoring
- **Hyperparameter Tuning**: Adjustable model parameters through the UI

## Project Structure

```
├── data/                   # Dataset storage and processing
├── models/                 # Trained ML models and utilities
├── web/                    # Web interface components
├── notebooks/              # Jupyter notebooks for exploration
├── scripts/                # Data processing and training scripts
└── requirements.txt        # Python dependencies
```

## Quick Start

1. Install dependencies: `pip install -r requirements.txt`
2. Download datasets: `python scripts/download_data.py`
3. Train models: `python scripts/train_models.py`
4. Launch web interface: `python web/app.py`

## Datasets Supported

- **Kepler Objects of Interest (KOI)**: Confirmed exoplanets, candidates, and false positives
- **TESS Objects of Interest (TOI)**: TESS mission classifications
- **K2 Planets and Candidates**: K2 mission data

## Model Performance

The system uses ensemble methods combining multiple algorithms for optimal accuracy in exoplanet classification.
