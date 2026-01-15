"""
Example usage of the Hindi Fake News Detection System
"""
import sys
sys.path.append('src')

from data_preprocessing import load_and_preprocess_data
from ml_models import train_ml_models
from predict import FakeNewsPredictor
import os

def example_training():
    """Example of training models"""
    print("=== Training Example ===")
    
    # Check if dataset exists
    data_path = 'data/dataset-merged.csv'
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        return
    
    # Train models
    print("Training ML models...")
    results, models = train_ml_models(data_path)
    
    # Print results
    for model_name, result in results.items():
        print(f"{model_name}: {result['accuracy']:.4f}")

def example_prediction():
    """Example of making predictions"""
    print("\n=== Prediction Example ===")
    
    # Check if model exists
    if not os.path.exists('models/best_ml_model.pkl'):
        print("Model not found. Please train first.")
        return
    
    # Load predictor
    predictor = FakeNewsPredictor(
        model_path='models/best_ml_model.pkl',
        vectorizer_path='models/tfidf_vectorizer.pkl',
        model_type='ml'
    )
    
    # Example texts
    test_texts = [
        "प्रधानमंत्री ने आज एक महत्वपूर्ण घोषणा की है",
        "यह एक झूठी खबर का उदाहरण है",
        "सरकार ने नई नीति की घोषणा की है"
    ]
    
    # Make predictions
    for text in test_texts:
        result = predictor.predict(text)
        print(f"\nText: {text}")
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence']:.4f}")

def example_data_preprocessing():
    """Example of data preprocessing"""
    print("\n=== Data Preprocessing Example ===")
    
    from data_preprocessing import HindiTextPreprocessor
    
    preprocessor = HindiTextPreprocessor()
    
    # Example text
    text = "यह एक परीक्षण समाचार है! 123 @#$"
    print(f"Original: {text}")
    
    # Clean text
    clean_text = preprocessor.clean_text(text)
    print(f"Cleaned: {clean_text}")
    
    # Stem text
    stemmed_text = preprocessor.stem_text(clean_text)
    print(f"Stemmed: {stemmed_text}")

def main():
    """Run all examples"""
    print("Hindi Fake News Detection - Examples")
    print("=" * 50)
    
    # Data preprocessing example
    example_data_preprocessing()
    
    # Training example (commented out to avoid long execution)
    # example_training()
    
    # Prediction example
    if os.path.exists('models/best_ml_model.pkl'):
        example_prediction()
    else:
        print("\nTo run prediction example, first train the models:")
        print("python train.py")

if __name__ == "__main__":
    main()