"""
Unit tests for Hindi fake news detection system
"""
import unittest
import sys
import os
sys.path.append('../src')

from data_preprocessing import HindiTextPreprocessor
from feature_extraction import FeatureExtractor
import pandas as pd

class TestDataPreprocessing(unittest.TestCase):
    def setUp(self):
        self.preprocessor = HindiTextPreprocessor()
    
    def test_clean_text(self):
        """Test text cleaning functionality"""
        text = "यह एक परीक्षण है! 123 @#$"
        cleaned = self.preprocessor.clean_text(text)
        
        # Should remove non-Devanagari characters
        self.assertNotIn('123', cleaned)
        self.assertNotIn('@', cleaned)
        self.assertNotIn('#', cleaned)
        self.assertNotIn('$', cleaned)
    
    def test_stem_text(self):
        """Test stemming functionality"""
        text = "लड़का लड़के लड़कों"
        stemmed = self.preprocessor.stem_text(text)
        
        # Should return stemmed version
        self.assertIsInstance(stemmed, str)
        self.assertGreater(len(stemmed), 0)

class TestFeatureExtraction(unittest.TestCase):
    def setUp(self):
        self.feature_extractor = FeatureExtractor(max_features=100)
        self.sample_texts = [
            "यह एक परीक्षण है",
            "यह दूसरा परीक्षण है",
            "तीसरा परीक्षण यहाँ है"
        ]
    
    def test_fit_transform(self):
        """Test TF-IDF fit and transform"""
        X = self.feature_extractor.fit_transform(self.sample_texts)
        
        # Should return sparse matrix
        self.assertEqual(X.shape[0], len(self.sample_texts))
        self.assertTrue(self.feature_extractor.is_fitted)
    
    def test_transform_without_fit(self):
        """Test transform without fitting should raise error"""
        with self.assertRaises(ValueError):
            self.feature_extractor.transform(self.sample_texts)

class TestModelIntegration(unittest.TestCase):
    def test_data_pipeline(self):
        """Test complete data preprocessing pipeline"""
        # Create sample dataframe
        data = {
            'text': ['यह सच्ची खबर है', 'यह झूठी खबर है'],
            'label': [0, 1]
        }
        df = pd.DataFrame(data)
        
        # Test preprocessing
        preprocessor = HindiTextPreprocessor()
        df_processed = preprocessor.preprocess_dataset(df)
        
        # Should have clean_text and stemmed_text columns
        self.assertIn('clean_text', df_processed.columns)
        self.assertIn('stemmed_text', df_processed.columns)
        
        # Test feature extraction
        feature_extractor = FeatureExtractor(max_features=100)
        X = feature_extractor.fit_transform(df_processed['stemmed_text'])
        
        # Should return proper shape
        self.assertEqual(X.shape[0], len(df_processed))

if __name__ == '__main__':
    unittest.main()