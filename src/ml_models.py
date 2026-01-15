"""
Traditional machine learning models for Hindi fake news detection
"""
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

class MLModels:
    def __init__(self):
        self.models = {
            'logistic_regression': LogisticRegression(max_iter=1000),
            'svm': SVC(kernel='linear'),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'naive_bayes': MultinomialNB()
        }
        self.trained_models = {}
        self.results = {}
    
    def train_model(self, model_name, X_train, y_train):
        """Train a specific model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not available")
        
        model = self.models[model_name]
        model.fit(X_train, y_train)
        self.trained_models[model_name] = model
        
        return model
    
    def evaluate_model(self, model_name, X_test, y_test):
        """Evaluate a trained model"""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained")
        
        model = self.trained_models[model_name]
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        self.results[model_name] = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred
        }
        
        return self.results[model_name]
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """Train and evaluate all models"""
        results = {}
        
        for model_name in self.models.keys():
            print(f"Training {model_name}...")
            self.train_model(model_name, X_train, y_train)
            result = self.evaluate_model(model_name, X_test, y_test)
            results[model_name] = result
            
            print(f"{model_name} Accuracy: {result['accuracy']:.4f}")
            print("-" * 50)
        
        return results
    
    def save_model(self, model_name, path):
        """Save a trained model"""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained")
        
        joblib.dump(self.trained_models[model_name], path)
    
    def load_model(self, model_name, path):
        """Load a trained model"""
        model = joblib.load(path)
        self.trained_models[model_name] = model
        return model
    
    def get_best_model(self):
        """Get the best performing model"""
        if not self.results:
            raise ValueError("No models trained yet")
        
        best_model_name = max(self.results.keys(), 
                             key=lambda x: self.results[x]['accuracy'])
        
        return best_model_name, self.trained_models[best_model_name]

def train_ml_models(data_path):
    """Main function to train all ML models"""
    from data_preprocessing import load_and_preprocess_data
    from feature_extraction import prepare_features
    
    # Load and preprocess data
    df = load_and_preprocess_data(data_path)
    
    # Prepare features
    X_train, X_test, y_train, y_test, feature_extractor = prepare_features(df)
    
    # Train models
    ml_models = MLModels()
    results = ml_models.train_all_models(X_train, X_test, y_train, y_test)
    
    # Save feature extractor
    feature_extractor.save_vectorizer('models/tfidf_vectorizer.pkl')
    
    # Save best model
    best_model_name, best_model = ml_models.get_best_model()
    ml_models.save_model(best_model_name, f'models/best_ml_model.pkl')
    
    print(f"Best model: {best_model_name}")
    print(f"Best accuracy: {results[best_model_name]['accuracy']:.4f}")
    
    return results, ml_models