#!/usr/bin/env python3
"""
Download NASA exoplanet datasets from official sources.
"""

import os
import requests
import pandas as pd
from pathlib import Path

# Create data directory
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Dataset URLs
DATASETS = {
    "kepler_koi": {
        "url": "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+koi&format=csv",
        "filename": "kepler_koi.csv",
        "description": "Kepler Objects of Interest"
    },
    "tess_toi": {
        "url": "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+toi&format=csv",
        "filename": "tess_toi.csv", 
        "description": "TESS Objects of Interest"
    },
    "k2_candidates": {
        "url": "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+k2candidates&format=csv",
        "filename": "k2_candidates.csv",
        "description": "K2 Planets and Candidates"
    }
}

def download_dataset(name, info):
    """Download a single dataset."""
    filepath = DATA_DIR / info["filename"]
    
    if filepath.exists():
        print(f"✓ {info['description']} already exists")
        return
    
    print(f"Downloading {info['description']}...")
    
    try:
        response = requests.get(info["url"], timeout=60)
        response.raise_for_status()
        
        with open(filepath, 'wb') as f:
            f.write(response.content)
        
        # Verify the download
        df = pd.read_csv(filepath)
        print(f"✓ Downloaded {info['description']}: {len(df)} records")
        
    except Exception as e:
        print(f"✗ Failed to download {info['description']}: {e}")
        if filepath.exists():
            filepath.unlink()

def main():
    """Download all datasets."""
    print("Downloading NASA exoplanet datasets...")
    
    for name, info in DATASETS.items():
        download_dataset(name, info)
    
    print("\nDataset download complete!")
    print(f"Data stored in: {DATA_DIR.absolute()}")

if __name__ == "__main__":
    main()