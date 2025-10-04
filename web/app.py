#!/usr/bin/env python3
"""
Flask web application for exoplanet detection.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import plotly.graph_objs as go
import plotly.utils

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.data_processor import ExoplanetDataProcessor
from models.ensemble_model import ExoplanetEnsemble

app = Flask(__name__)
CORS(app)

# Global variables for loaded models
loaded_models = {}
loaded_processors = {}
model_stats = {}

def load_trained_models():
    """Load all trained models and processors."""
    models_dir = Path("models/trained")
    
    if not models_dir.exists():
        print("No trained models found. Please run training first.")
        return
    
    # Load each dataset's model
    datasets = ["kepler", "tess", "k2"]
    
    for dataset in datasets:
        model_path = models_dir / f"{dataset}_ensemble.joblib"
        processor_path = models_dir / f"{dataset}_processor.joblib"
        
        if model_path.exists() and processor_path.exists():
            try:
                # Load model
                ensemble = ExoplanetEnsemble()
                ensemble.load_model(model_path)
                loaded_models[dataset] = ensemble
                
                # Load processor
                processor = joblib.load(processor_path)
                loaded_processors[dataset] = processor
                
                # Calculate basic stats
                model_stats[dataset] = {
                    'n_models': len(ensemble.models),
                    'model_types': list(ensemble.models.keys()),
                    'weights': ensemble.weights,
                    'classes': ensemble.classes_.tolist() if hasattr(ensemble.classes_, 'tolist') else list(ensemble.classes_)
                }
                
                print(f"Loaded {dataset} model successfully")
                
            except Exception as e:
                print(f"Error loading {dataset} model: {e}")
    
    print(f"Loaded {len(loaded_models)} models: {list(loaded_models.keys())}")

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')

@app.route('/api/models')
def get_models():
    """Get available models and their statistics."""
    return jsonify({
        'models': list(loaded_models.keys()),
        'stats': model_stats
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make predictions on uploaded data."""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        model_name = data.get('model', 'kepler')
        features = data.get('features', {})
        
        if model_name not in loaded_models:
            return jsonify({'error': f'Model {model_name} not available'}), 400
        
        # Convert features to DataFrame
        df = pd.DataFrame([features])
        
        # Get model and processor
        model = loaded_models[model_name]
        processor = loaded_processors[model_name]
        
        # Process features
        X_processed = processor.transform(df)
        
        # Make prediction
        prediction = model.predict(X_processed)[0]
        probabilities = model.predict_proba(X_processed)[0]
        
        # Get class names
        class_names = ['FALSE_POSITIVE', 'CANDIDATE', 'CONFIRMED']  # Adjust based on your classes
        
        result = {
            'prediction': int(prediction),
            'prediction_label': class_names[prediction] if prediction < len(class_names) else f'Class_{prediction}',
            'probabilities': {
                class_names[i] if i < len(class_names) else f'Class_{i}': float(prob) 
                for i, prob in enumerate(probabilities)
            },
            'confidence': float(max(probabilities))
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    """Make predictions on batch data (CSV upload)."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        model_name = request.form.get('model', 'kepler')
        
        if model_name not in loaded_models:
            return jsonify({'error': f'Model {model_name} not available'}), 400
        
        # Read CSV
        df = pd.read_csv(file)
        
        # Get model and processor
        model = loaded_models[model_name]
        processor = loaded_processors[model_name]
        
        # Process features
        X_processed = processor.transform(df)
        
        # Make predictions
        predictions = model.predict(X_processed)
        probabilities = model.predict_proba(X_processed)
        
        # Prepare results
        class_names = ['FALSE_POSITIVE', 'CANDIDATE', 'CONFIRMED']
        
        results = []
        for i, (pred, probs) in enumerate(zip(predictions, probabilities)):
            results.append({
                'row': i,
                'prediction': int(pred),
                'prediction_label': class_names[pred] if pred < len(class_names) else f'Class_{pred}',
                'confidence': float(max(probs)),
                'probabilities': {
                    class_names[j] if j < len(class_names) else f'Class_{j}': float(prob) 
                    for j, prob in enumerate(probs)
                }
            })
        
        return jsonify({
            'results': results,
            'summary': {
                'total_samples': len(results),
                'predictions_by_class': {
                    class_names[i] if i < len(class_names) else f'Class_{i}': int(np.sum(predictions == i))
                    for i in range(len(class_names))
                }
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/feature_importance/<model_name>')
def get_feature_importance(model_name):
    """Get feature importance for a model."""
    try:
        if model_name not in loaded_models:
            return jsonify({'error': f'Model {model_name} not available'}), 400
        
        model = loaded_models[model_name]
        processor = loaded_processors[model_name]
        
        # Get feature importance
        feature_names = processor.get_feature_importance_names()
        importance = model.get_feature_importance(feature_names)
        
        if importance is None:
            return jsonify({'error': 'Feature importance not available'}), 400
        
        # Sort by importance
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        
        return jsonify({
            'features': [{'name': name, 'importance': float(imp)} for name, imp in sorted_features]
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model_performance/<model_name>')
def get_model_performance(model_name):
    """Get model performance visualization data."""
    try:
        if model_name not in loaded_models:
            return jsonify({'error': f'Model {model_name} not available'}), 400
        
        stats = model_stats.get(model_name, {})
        
        # Create performance visualization data
        model_weights = stats.get('weights', {})
        
        # Pie chart data for model weights
        pie_data = {
            'labels': list(model_weights.keys()),
            'values': list(model_weights.values()),
            'type': 'pie'
        }
        
        return jsonify({
            'model_composition': pie_data,
            'stats': stats
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Loading trained models...")
    load_trained_models()
    
    if not loaded_models:
        print("Warning: No models loaded. Please train models first using 'python scripts/train_models.py'")
    
    print("Starting Flask application...")
    app.run(debug=True, host='0.0.0.0', port=5000)