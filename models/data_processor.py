"""
Data preprocessing utilities for exoplanet detection.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

class ExoplanetDataProcessor:
    """Handles preprocessing of exoplanet datasets."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_selector = SelectKBest(f_classif, k=20)
        self.feature_names = None
        self.target_mapping = None
        
    def load_kepler_data(self, filepath):
        """Load and preprocess Kepler KOI data."""
        df = pd.read_csv(filepath)
        
        # Key features for exoplanet detection
        feature_cols = [
            'koi_period', 'koi_impact', 'koi_duration', 'koi_depth',
            'koi_prad', 'koi_teq', 'koi_insol', 'koi_dor',
            'koi_count', 'koi_num_transits', 'koi_max_sngle_ev',
            'koi_max_mult_ev', 'ra', 'dec', 'koi_kepmag'
        ]
        
        # Target column
        target_col = 'koi_disposition'
        
        return self._process_dataset(df, feature_cols, target_col)
    
    def load_tess_data(self, filepath):
        """Load and preprocess TESS TOI data."""
        df = pd.read_csv(filepath)
        
        feature_cols = [
            'pl_orbper', 'pl_tranmid', 'pl_trandur', 'pl_trandep',
            'pl_rade', 'pl_teq', 'pl_insol', 'pl_imppar',
            'st_teff', 'st_rad', 'st_mass', 'st_logg'
        ]
        
        target_col = 'tfopwg_disp'
        
        return self._process_dataset(df, feature_cols, target_col)
    
    def load_k2_data(self, filepath):
        """Load and preprocess K2 data."""
        df = pd.read_csv(filepath)
        
        feature_cols = [
            'pl_orbper', 'pl_tranmid', 'pl_trandur', 'pl_trandep',
            'pl_rade', 'pl_teq', 'pl_insol', 'pl_imppar',
            'st_teff', 'st_rad', 'st_mass', 'st_logg'
        ]
        
        target_col = 'pl_disposition'
        
        return self._process_dataset(df, feature_cols, target_col)
    
    def _process_dataset(self, df, feature_cols, target_col):
        """Generic dataset processing."""
        # Filter available columns
        available_features = [col for col in feature_cols if col in df.columns]
        
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        
        # Extract features and target
        X = df[available_features].copy()
        y = df[target_col].copy()
        
        # Remove rows with missing target
        mask = y.notna()
        X = X[mask]
        y = y[mask]
        
        # Simplify target classes
        y = self._simplify_labels(y)
        
        # Handle missing values in features
        X_imputed = pd.DataFrame(
            self.imputer.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # Create additional features
        X_enhanced = self._create_features(X_imputed)
        
        self.feature_names = X_enhanced.columns.tolist()
        
        return X_enhanced, y
    
    def _simplify_labels(self, y):
        """Simplify target labels to binary or multi-class."""
        # Map various dispositions to standard categories
        label_map = {
            # Confirmed planets
            'CONFIRMED': 'CONFIRMED',
            'CANDIDATE': 'CANDIDATE', 
            'FALSE POSITIVE': 'FALSE_POSITIVE',
            'NOT DISPOSITIONED': 'CANDIDATE',
            # TESS specific
            'PC': 'CANDIDATE',
            'CP': 'CONFIRMED',
            'FP': 'FALSE_POSITIVE',
            'KP': 'CONFIRMED',
            'APC': 'CANDIDATE'
        }
        
        y_mapped = y.map(label_map).fillna('CANDIDATE')
        
        # Store mapping for later use
        self.target_mapping = {v: k for k, v in enumerate(y_mapped.unique())}
        
        return y_mapped.map(self.target_mapping)
    
    def _create_features(self, X):
        """Create additional engineered features."""
        X_new = X.copy()
        
        # Ratios and combinations that might be informative
        if 'koi_period' in X.columns and 'koi_duration' in X.columns:
            X_new['period_duration_ratio'] = X['koi_period'] / (X['koi_duration'] + 1e-8)
        
        if 'koi_depth' in X.columns and 'koi_prad' in X.columns:
            X_new['depth_radius_ratio'] = X['koi_depth'] / (X['koi_prad'] + 1e-8)
        
        # Log transforms for skewed features
        period_cols = [col for col in X.columns if 'period' in col.lower()]
        for col in period_cols:
            if X[col].min() > 0:
                X_new[f'{col}_log'] = np.log(X[col] + 1)
        
        return X_new
    
    def fit_transform(self, X, y):
        """Fit preprocessor and transform data."""
        # Feature selection
        X_selected = self.feature_selector.fit_transform(X, y)
        
        # Get selected feature names
        selected_mask = self.feature_selector.get_support()
        self.selected_features = [name for name, selected in zip(self.feature_names, selected_mask) if selected]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_selected)
        
        return X_scaled, y
    
    def transform(self, X):
        """Transform new data using fitted preprocessor."""
        # Select same features
        X_selected = X[self.selected_features]
        
        # Handle missing values
        X_imputed = pd.DataFrame(
            self.imputer.transform(X_selected),
            columns=X_selected.columns
        )
        
        # Scale
        X_scaled = self.scaler.transform(X_imputed)
        
        return X_scaled
    
    def get_feature_importance_names(self):
        """Get names of selected features."""
        return self.selected_features if hasattr(self, 'selected_features') else self.feature_names