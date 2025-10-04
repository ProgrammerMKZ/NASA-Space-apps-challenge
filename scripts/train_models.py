#!/usr/bin/env python3
"""
Train exoplanet detection models on NASA datasets.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.data_processor import ExoplanetDataProcessor
from models.ensemble_model import ExoplanetEnsemble

def train_on_dataset(dataset_name, data_path, processor_method):
    """Train model on a specific dataset."""
    print(f"\n{'='*50}")
    print(f"Training on {dataset_name}")
    print(f"{'='*50}")
    
    # Initialize processor
    processor = ExoplanetDataProcessor()
    
    # Load and process data
    try:
        X, y = processor_method(processor, data_path)
        print(f"Loaded {len(X)} samples with {X.shape[1]} features")
        print(f"Class distribution: {pd.Series(y).value_counts().to_dict()}")
        
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        return None, None, None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit processor and transform data
    X_train_processed, y_train = processor.fit_transform(X_train, y_train)
    X_test_processed = processor.transform(X_test)
    
    print(f"After preprocessing: {X_train_processed.shape[1]} features selected")
    
    # Train ensemble model
    ensemble = ExoplanetEnsemble(use_smote=True)
    ensemble.fit(X_train_processed, y_train)
    
    # Evaluate model
    results = ensemble.evaluate(X_test_processed, y_test)
    
    print(f"\nModel Performance:")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, results['predictions']))
    
    # Save model and processor
    models_dir = Path("models/trained")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / f"{dataset_name}_ensemble.joblib"
    processor_path = models_dir / f"{dataset_name}_processor.joblib"
    
    ensemble.save_model(model_path)
    
    # Save processor
    import joblib
    joblib.dump(processor, processor_path)
    
    return ensemble, processor, results

def create_performance_plots(results_dict):
    """Create performance visualization plots."""
    plots_dir = Path("plots")
    plots_dir.mkdir(exist_ok=True)
    
    # Accuracy comparison
    accuracies = {name: results['accuracy'] for name, results in results_dict.items() if results}
    
    if accuracies:
        plt.figure(figsize=(10, 6))
        datasets = list(accuracies.keys())
        scores = list(accuracies.values())
        
        bars = plt.bar(datasets, scores, color=['skyblue', 'lightcoral', 'lightgreen'])
        plt.title('Model Accuracy by Dataset', fontsize=16, fontweight='bold')
        plt.ylabel('Accuracy', fontsize=12)
        plt.xlabel('Dataset', fontsize=12)
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'model_accuracy_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Performance plots saved to {plots_dir}")

def main():
    """Main training pipeline."""
    print("Exoplanet Detection Model Training Pipeline")
    print("=" * 50)
    
    # Dataset configurations
    datasets = {
        "kepler": {
            "path": "data/kepler_koi.csv",
            "processor_method": ExoplanetDataProcessor.load_kepler_data
        },
        "tess": {
            "path": "data/tess_toi.csv", 
            "processor_method": ExoplanetDataProcessor.load_tess_data
        },
        "k2": {
            "path": "data/k2_candidates.csv",
            "processor_method": ExoplanetDataProcessor.load_k2_data
        }
    }
    
    results_dict = {}
    
    # Train on each dataset
    for name, config in datasets.items():
        data_path = Path(config["path"])
        
        if not data_path.exists():
            print(f"Dataset {name} not found at {data_path}. Skipping...")
            continue
        
        ensemble, processor, results = train_on_dataset(
            name, data_path, config["processor_method"]
        )
        
        if results:
            results_dict[name] = results
    
    # Create performance visualizations
    if results_dict:
        create_performance_plots(results_dict)
        
        print(f"\n{'='*50}")
        print("Training Complete!")
        print(f"{'='*50}")
        print(f"Trained models: {list(results_dict.keys())}")
        print("Models saved in: models/trained/")
        print("Performance plots saved in: plots/")
    else:
        print("No datasets were successfully processed. Please check data availability.")

if __name__ == "__main__":
    main()