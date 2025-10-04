"""
Ensemble model for exoplanet detection using multiple algorithms.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

class ExoplanetEnsemble:
    """Ensemble model combining multiple ML algorithms."""
    
    def __init__(self, use_smote=True):
        self.use_smote = use_smote
        self.models = {}
        self.weights = {}
        self.classes_ = None
        self.smote = SMOTE(random_state=42) if use_smote else None
        
    def _initialize_models(self, n_classes):
        """Initialize base models with optimized hyperparameters."""
        
        # Calculate class weights for imbalanced data
        if hasattr(self, 'y_train_'):
            class_weights = compute_class_weight(
                'balanced', 
                classes=np.unique(self.y_train_), 
                y=self.y_train_
            )
            weight_dict = dict(zip(np.unique(self.y_train_), class_weights))
        else:
            weight_dict = 'balanced'
        
        self.models = {
            'random_forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight=weight_dict,
                random_state=42,
                n_jobs=-1
            ),
            'xgboost': xgb.XGBClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss',
                verbosity=0
            ),
            'lightgbm': lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight=weight_dict,
                random_state=42,
                verbosity=-1
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            ),
            'logistic_regression': LogisticRegression(
                class_weight=weight_dict,
                random_state=42,
                max_iter=1000
            )
        }
        
        # Add SVM only for smaller datasets (computationally expensive)
        if hasattr(self, 'X_train_') and len(self.X_train_) < 10000:
            self.models['svm'] = SVC(
                kernel='rbf',
                class_weight=weight_dict,
                probability=True,
                random_state=42
            )
    
    def fit(self, X, y):
        """Train the ensemble model."""
        self.X_train_ = X
        self.y_train_ = y
        self.classes_ = np.unique(y)
        
        # Apply SMOTE for class balancing
        if self.use_smote and self.smote:
            X_resampled, y_resampled = self.smote.fit_resample(X, y)
        else:
            X_resampled, y_resampled = X, y
        
        # Initialize models
        self._initialize_models(len(self.classes_))
        
        # Train each model and calculate weights based on cross-validation
        cv_scores = {}
        
        print("Training ensemble models...")
        for name, model in self.models.items():
            print(f"Training {name}...")
            
            # Cross-validation to estimate model performance
            cv_score = cross_val_score(
                model, X_resampled, y_resampled, 
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='accuracy',
                n_jobs=-1
            ).mean()
            
            cv_scores[name] = cv_score
            
            # Train on full dataset
            model.fit(X_resampled, y_resampled)
            
            print(f"{name} CV accuracy: {cv_score:.4f}")
        
        # Calculate ensemble weights based on performance
        total_score = sum(cv_scores.values())
        self.weights = {name: score/total_score for name, score in cv_scores.items()}
        
        print(f"\nEnsemble weights: {self.weights}")
        
        return self
    
    def predict_proba(self, X):
        """Predict class probabilities using weighted ensemble."""
        if not self.models:
            raise ValueError("Model not fitted yet")
        
        # Get predictions from each model
        predictions = {}
        for name, model in self.models.items():
            try:
                pred_proba = model.predict_proba(X)
                predictions[name] = pred_proba
            except Exception as e:
                print(f"Warning: {name} prediction failed: {e}")
                continue
        
        if not predictions:
            raise ValueError("No models produced valid predictions")
        
        # Weighted average of predictions
        ensemble_proba = np.zeros_like(list(predictions.values())[0])
        total_weight = 0
        
        for name, pred_proba in predictions.items():
            weight = self.weights.get(name, 0)
            ensemble_proba += weight * pred_proba
            total_weight += weight
        
        # Normalize if weights don't sum to 1
        if total_weight > 0:
            ensemble_proba /= total_weight
        
        return ensemble_proba
    
    def predict(self, X):
        """Predict classes using ensemble."""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance."""
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        
        # Classification report
        target_names = [f"Class_{i}" for i in range(len(self.classes_))]
        report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_proba
        }
    
    def get_feature_importance(self, feature_names=None):
        """Get feature importance from tree-based models."""
        importance_dict = {}
        
        tree_models = ['random_forest', 'xgboost', 'lightgbm', 'gradient_boosting']
        
        for name in tree_models:
            if name in self.models:
                model = self.models[name]
                if hasattr(model, 'feature_importances_'):
                    importance_dict[name] = model.feature_importances_
        
        if not importance_dict:
            return None
        
        # Average importance across models
        avg_importance = np.mean(list(importance_dict.values()), axis=0)
        
        if feature_names:
            return dict(zip(feature_names, avg_importance))
        else:
            return avg_importance
    
    def save_model(self, filepath):
        """Save the trained ensemble model."""
        model_data = {
            'models': self.models,
            'weights': self.weights,
            'classes_': self.classes_,
            'use_smote': self.use_smote
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained ensemble model."""
        model_data = joblib.load(filepath)
        self.models = model_data['models']
        self.weights = model_data['weights']
        self.classes_ = model_data['classes_']
        self.use_smote = model_data.get('use_smote', True)
        print(f"Model loaded from {filepath}")
        return self