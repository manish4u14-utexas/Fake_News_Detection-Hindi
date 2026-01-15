"""
Main training script for Hindi fake news detection
"""
import os
import sys
sys.path.append('src')

from ml_models import train_ml_models
from dl_models import train_dl_models
from evaluation import evaluate_all_models

def main():
    """Main training function"""
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('docs', exist_ok=True)
    
    # Data path
    data_path = 'data/dataset-merged.csv'
    
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        print("Please ensure the dataset is in the correct location.")
        return
    
    print("Starting Hindi Fake News Detection Training...")
    print("=" * 50)
    
    # Train ML models
    print("Training Machine Learning Models...")
    ml_results, ml_models = train_ml_models(data_path)
    
    print("\n" + "=" * 50)
    
    # Train DL models
    print("Training Deep Learning Models...")
    dl_results, dl_models = train_dl_models(data_path)
    
    print("\n" + "=" * 50)
    
    # Evaluate all models
    print("Evaluating All Models...")
    evaluator, report = evaluate_all_models(ml_results, dl_results)
    
    print("\nTraining completed successfully!")
    print("Models saved in 'models/' directory")
    print("Evaluation results saved in 'docs/' directory")

if __name__ == "__main__":
    main()