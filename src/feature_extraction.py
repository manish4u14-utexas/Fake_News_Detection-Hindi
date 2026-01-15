"""
Feature extraction utilities for Hindi text
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib

class FeatureExtractor:
    def __init__(self, max_features=5000):
        self.max_features = max_features
        self.tfidf = TfidfVectorizer(max_features=max_features)
        self.is_fitted = False
    
    def fit_transform(self, texts):
        """Fit TF-IDF vectorizer and transform texts"""
        X = self.tfidf.fit_transform(texts)
        self.is_fitted = True
        return X
    
    def transform(self, texts):
        """Transform texts using fitted vectorizer"""
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Call fit_transform first.")
        return self.tfidf.transform(texts)
    
    def get_feature_names(self):
        """Get feature names from TF-IDF vectorizer"""
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted.")
        return self.tfidf.get_feature_names_out()
    
    def save_vectorizer(self, path):
        """Save the fitted vectorizer"""
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted.")
        joblib.dump(self.tfidf, path)
    
    def load_vectorizer(self, path):
        """Load a fitted vectorizer"""
        self.tfidf = joblib.load(path)
        self.is_fitted = True

def prepare_features(df, text_column='stemmed_text', test_size=0.2, random_state=42):
    """Prepare features for training"""
    X = df[text_column]
    y = df['label']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Initialize feature extractor
    feature_extractor = FeatureExtractor()
    
    # Fit and transform training data
    X_train_tfidf = feature_extractor.fit_transform(X_train)
    
    # Transform test data
    X_test_tfidf = feature_extractor.transform(X_test)
    
    return X_train_tfidf, X_test_tfidf, y_train, y_test, feature_extractor