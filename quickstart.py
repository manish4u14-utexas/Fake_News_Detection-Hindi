#!/usr/bin/env python3
"""
Quick start script for Hindi Fake News Detection
"""
import sys
import os
sys.path.append('src')

def test_data_loading():
    """Test data loading"""
    print("🔍 Testing data loading...")
    try:
        from data_preprocessing import load_and_preprocess_data
        df = load_and_preprocess_data('data/dataset-merged.csv')
        print(f"✅ Data loaded successfully: {df.shape[0]} samples")
        print(f"   Columns: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return None

def test_feature_extraction(df):
    """Test feature extraction"""
    print("\n🔍 Testing feature extraction...")
    try:
        from feature_extraction import prepare_features
        X_train, X_test, y_train, y_test, feature_extractor = prepare_features(df)
        print(f"✅ Feature extraction successful")
        print(f"   Training samples: {X_train.shape[0]}")
        print(f"   Test samples: {X_test.shape[0]}")
        print(f"   Features: {X_train.shape[1]}")
        return X_train, X_test, y_train, y_test, feature_extractor
    except Exception as e:
        print(f"❌ Feature extraction failed: {e}")
        return None, None, None, None, None

def test_ml_model(X_train, X_test, y_train, y_test):
    """Test a single ML model"""
    print("\n🔍 Testing ML model (Logistic Regression)...")
    try:
        from ml_models import MLModels
        ml_models = MLModels()
        
        # Train only logistic regression for quick test
        model = ml_models.train_model('logistic_regression', X_train, y_train)
        result = ml_models.evaluate_model('logistic_regression', X_test, y_test)
        
        print(f"✅ ML model training successful")
        print(f"   Accuracy: {result['accuracy']:.4f}")
        return ml_models
    except Exception as e:
        print(f"❌ ML model training failed: {e}")
        return None

def main():
    """Main quick start function"""
    print("🚀 Hindi Fake News Detection - Quick Start Test")
    print("=" * 50)
    
    # Test data loading
    df = test_data_loading()
    if df is None:
        return
    
    # Test feature extraction
    X_train, X_test, y_train, y_test, feature_extractor = test_feature_extraction(df)
    if X_train is None:
        return
    
    # Test ML model
    ml_models = test_ml_model(X_train, X_test, y_train, y_test)
    if ml_models is None:
        return
    
    print("\n🎉 All tests passed! Your project structure is working correctly.")
    print("\nNext steps:")
    print("1. Run 'python train.py' to train all models")
    print("2. Run 'streamlit run app.py' to start the web interface")
    print("3. Check the README.md for more detailed instructions")

if __name__ == "__main__":
    main()