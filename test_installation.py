#!/usr/bin/env python3
"""
Test script to verify the exoplanet detection system installation.
"""

import sys
import importlib
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported."""
    required_packages = [
        'pandas', 'numpy', 'sklearn', 'xgboost', 'lightgbm',
        'matplotlib', 'seaborn', 'plotly', 'flask', 'joblib',
        'requests', 'scipy', 'imblearn'
    ]
    
    print("Testing package imports...")
    failed_imports = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {package}")
        except ImportError as e:
            print(f"✗ {package}: {e}")
            failed_imports.append(package)
    
    return len(failed_imports) == 0

def test_project_structure():
    """Test if project structure is correct."""
    print("\nTesting project structure...")
    
    required_paths = [
        'data',
        'models',
        'web',
        'scripts',
        'notebooks',
        'requirements.txt',
        'README.md',
        'scripts/download_data.py',
        'scripts/train_models.py',
        'models/data_processor.py',
        'models/ensemble_model.py',
        'web/app.py',
        'web/templates/index.html',
        'web/static/js/app.js'
    ]
    
    missing_paths = []
    
    for path in required_paths:
        if Path(path).exists():
            print(f"✓ {path}")
        else:
            print(f"✗ {path}")
            missing_paths.append(path)
    
    return len(missing_paths) == 0

def test_data_availability():
    """Test if datasets are available."""
    print("\nTesting data availability...")
    
    data_files = [
        'data/kepler_koi.csv',
        'data/tess_toi.csv', 
        'data/k2_candidates.csv'
    ]
    
    available_datasets = []
    
    for data_file in data_files:
        if Path(data_file).exists():
            print(f"✓ {data_file}")
            available_datasets.append(data_file)
        else:
            print(f"✗ {data_file} (run 'python scripts/download_data.py')")
    
    return len(available_datasets) > 0

def test_trained_models():
    """Test if trained models are available."""
    print("\nTesting trained models...")
    
    models_dir = Path("models/trained")
    if not models_dir.exists():
        print("✗ models/trained directory not found")
        return False
    
    model_files = list(models_dir.glob("*.joblib"))
    
    if len(model_files) > 0:
        for model_file in model_files:
            print(f"✓ {model_file}")
        return True
    else:
        print("✗ No trained models found (run 'python scripts/train_models.py')")
        return False

def test_web_components():
    """Test web application components."""
    print("\nTesting web components...")
    
    try:
        # Test Flask app import
        sys.path.append('web')
        from app import app
        print("✓ Flask app can be imported")
        
        # Test if app can be created
        with app.test_client() as client:
            print("✓ Flask test client created")
        
        return True
        
    except Exception as e:
        print(f"✗ Web app test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Exoplanet Detection AI - Installation Test")
    print("=" * 50)
    
    tests = [
        ("Package Imports", test_imports),
        ("Project Structure", test_project_structure),
        ("Data Availability", test_data_availability),
        ("Trained Models", test_trained_models),
        ("Web Components", test_web_components)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"✗ {test_name} failed with error: {e}")
            results[test_name] = False
    
    # Summary
    print(f"\n{'='*50}")
    print("TEST SUMMARY")
    print(f"{'='*50}")
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your installation is ready.")
        print("\nNext steps:")
        print("1. Start the web app: python web/app.py")
        print("2. Open browser to: http://localhost:5000")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the issues above.")
        
        if not results.get("Package Imports", True):
            print("- Install missing packages: pip install -r requirements.txt")
        
        if not results.get("Data Availability", True):
            print("- Download datasets: python scripts/download_data.py")
        
        if not results.get("Trained Models", True):
            print("- Train models: python scripts/train_models.py")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)