"""
Data preprocessing utilities for Hindi text
"""
import pandas as pd
import re
from hindi_stopwords import get_stopwords
import snowballstemmer

class HindiTextPreprocessor:
    def __init__(self):
        self.hindi_stopwords = set(get_stopwords())
        self.stemmer = snowballstemmer.stemmer('hindi')
    
    def clean_text(self, text):
        """Clean Hindi text by removing non-Devanagari characters and stopwords"""
        # Remove non-Hindi characters and punctuation
        text = re.sub(r'[^\u0900-\u097F\s]', '', str(text))
        text = text.lower()
        
        # Tokenize and remove stopwords
        tokens = text.split()
        tokens = [word for word in tokens if word not in self.hindi_stopwords]
        
        return ' '.join(tokens)
    
    def stem_text(self, text):
        """Apply stemming to Hindi text"""
        tokens = text.split()
        stemmed_tokens = [self.stemmer.stemWord(word) for word in tokens]
        return ' '.join(stemmed_tokens)
    
    def preprocess_dataset(self, df, text_column='text'):
        """Preprocess entire dataset"""
        df = df.copy()
        
        # Clean text
        df['clean_text'] = df[text_column].apply(self.clean_text)
        
        # Apply stemming
        df['stemmed_text'] = df['clean_text'].apply(self.stem_text)
        
        return df

def load_and_preprocess_data(file_path):
    """Load and preprocess the dataset"""
    df = pd.read_csv(file_path)
    
    # Remove any null values
    df = df.dropna(subset=['text'])
    
    # Initialize preprocessor
    preprocessor = HindiTextPreprocessor()
    
    # Preprocess the data
    df = preprocessor.preprocess_dataset(df)
    
    return df