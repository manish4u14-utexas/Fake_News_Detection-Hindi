"""
Prediction interface for Hindi fake news detection
"""
import joblib
import tensorflow as tf
from data_preprocessing import HindiTextPreprocessor
from feature_extraction import FeatureExtractor

class FakeNewsPredictor:
    def __init__(self, model_path, vectorizer_path=None, model_type='ml'):
        self.model_type = model_type
        self.preprocessor = HindiTextPreprocessor()
        
        if model_type == 'ml':
            self.model = joblib.load(model_path)
            if vectorizer_path:
                self.feature_extractor = FeatureExtractor()
                self.feature_extractor.load_vectorizer(vectorizer_path)
            else:
                raise ValueError("Vectorizer path required for ML models")
        elif model_type == 'dl':
            self.model = tf.keras.models.load_model(model_path)
            # For DL models, you'd need to save and load the tokenizer separately
        else:
            raise ValueError("Model type must be 'ml' or 'dl'")
    
    def preprocess_text(self, text):
        """Preprocess input text"""
        clean_text = self.preprocessor.clean_text(text)
        stemmed_text = self.preprocessor.stem_text(clean_text)
        return stemmed_text
    
    def predict(self, text):
        """Predict if news is fake or real"""
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        if self.model_type == 'ml':
            # Transform text using TF-IDF
            text_vector = self.feature_extractor.transform([processed_text])
            
            # Make prediction
            prediction = self.model.predict(text_vector)[0]
            probability = self.model.predict_proba(text_vector)[0]
            
            # Get model name
            model_type = type(self.model).__name__
            model_mapping = {
                'LogisticRegression': 'Logistic Regression',
                'SVC': 'Support Vector Machine (SVM)',
                'RandomForestClassifier': 'Random Forest',
                'MultinomialNB': 'Naive Bayes'
            }
            readable_name = model_mapping.get(model_type, model_type)
            
            return {
                'prediction': int(prediction),
                'label': 'Fake' if prediction == 1 else 'Real',
                'confidence': max(probability),
                'probabilities': {
                    'Real': probability[0],
                    'Fake': probability[1]
                },
                'model_used': readable_name
            }
        
        elif self.model_type == 'dl':
            # For DL models, you'd need to implement sequence preparation
            # This is a simplified version
            prediction_prob = self.model.predict([processed_text])[0][0]
            prediction = 1 if prediction_prob > 0.5 else 0
            
            return {
                'prediction': int(prediction),
                'label': 'Fake' if prediction == 1 else 'Real',
                'confidence': prediction_prob if prediction == 1 else 1 - prediction_prob,
                'probability': float(prediction_prob)
            }
    
    def predict_batch(self, texts):
        """Predict multiple texts"""
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results

def load_best_model():
    """Load the best performing model"""
    try:
        predictor = FakeNewsPredictor(
            model_path='models/best_ml_model.pkl',
            vectorizer_path='models/tfidf_vectorizer.pkl',
            model_type='ml'
        )
        return predictor
    except FileNotFoundError:
        print("Best model not found. Please train models first.")
        return None

# Example usage
if __name__ == "__main__":
    # Load predictor
    predictor = load_best_model()
    
    if predictor:
        # Show which model is being used
        import joblib
        model = joblib.load('models/best_ml_model.pkl')
        model_type = type(model).__name__
        
        model_mapping = {
            'LogisticRegression': 'Logistic Regression',
            'SVC': 'Support Vector Machine (SVM)',
            'RandomForestClassifier': 'Random Forest',
            'MultinomialNB': 'Naive Bayes'
        }
        
        readable_name = model_mapping.get(model_type, model_type)
        
        print(f"🤖 Using Model: {readable_name}")
        print("=" * 40)
        
        # Test prediction
        test_text = "यह एक परीक्षण समाचार है"
        result = predictor.predict(test_text)
        
        print(f"Text: {test_text}")
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Model: {readable_name}")