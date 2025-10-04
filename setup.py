#!/usr/bin/env python3
"""
Setup script for the Exoplanet Detection AI system.
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed: {e}")
        if e.stdout:
            print(f"STDOUT: {e.stdout}")
        if e.stderr:
            print(f"STDERR: {e.stderr}")
        return False

def main():
    """Main setup process."""
    print("Exoplanet Detection AI - Setup Script")
    print("=" * 50)
    
    # Create necessary directories
    directories = ['data', 'models/trained', 'plots', 'web/static/css']
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    # Install Python dependencies
    print(f"\nInstalling Python dependencies...")
    if run_command(f"{sys.executable} -m pip install -r requirements.txt", "Installing dependencies"):
        print("✓ All dependencies installed successfully")
    else:
        print("✗ Failed to install dependencies. Please install manually.")
        return False
    
    # Download datasets
    print(f"\nDownloading NASA exoplanet datasets...")
    if run_command(f"{sys.executable} scripts/download_data.py", "Downloading datasets"):
        print("✓ Datasets downloaded successfully")
    else:
        print("✗ Failed to download datasets. Please check your internet connection.")
        return False
    
    # Train models
    print(f"\nTraining machine learning models...")
    print("This may take several minutes depending on your system...")
    if run_command(f"{sys.executable} scripts/train_models.py", "Training models"):
        print("✓ Models trained successfully")
    else:
        print("✗ Failed to train models. Please check the error messages above.")
        return False
    
    print(f"\n{'='*50}")
    print("SETUP COMPLETE!")
    print(f"{'='*50}")
    print("Your exoplanet detection system is ready to use!")
    print("\nNext steps:")
    print("1. Start the web interface: python web/app.py")
    print("2. Open your browser to: http://localhost:5000")
    print("3. Explore the data: jupyter notebook notebooks/data_exploration.ipynb")
    print("\nFor help and documentation, see README.md")

if __name__ == "__main__":
    main()