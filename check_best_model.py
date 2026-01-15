"""Check which model is the best model"""
import joblib
import sys
sys.path.append('src')

def identify_best_model():
    """Identify which model is saved as best_ml_model.pkl"""
    try:
        # Load the best model
        model = joblib.load('models/best_ml_model.pkl')
        
        # Get model type
        model_type = type(model).__name__
        
        # Map sklearn model names to readable names
        model_mapping = {
            'LogisticRegression': 'Logistic Regression',
            'SVC': 'Support Vector Machine (SVM)',
            'RandomForestClassifier': 'Random Forest',
            'MultinomialNB': 'Naive Bayes'
        }
        
        readable_name = model_mapping.get(model_type, model_type)
        
        print(f"🎯 Best Model Information:")
        print(f"   Model Type: {readable_name}")
        print(f"   Technical Name: {model_type}")
        print(f"   File: best_ml_model.pkl")
        
        # Show model parameters
        print(f"\n📋 Model Parameters:")
        if hasattr(model, 'get_params'):
            params = model.get_params()
            for key, value in list(params.items())[:5]:  # Show first 5 params
                print(f"   {key}: {value}")
        
        return readable_name, model_type
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

if __name__ == "__main__":
    identify_best_model()