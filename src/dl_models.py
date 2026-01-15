"""
Deep learning models for Hindi fake news detection
"""
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Conv1D, GlobalMaxPooling1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
import numpy as np

# Configure GPU for Mac
def configure_gpu():
    """Configure GPU settings for Mac"""
    # For Mac with Apple Silicon (M1/M2/M3)
    try:
        # Enable memory growth to avoid allocating all GPU memory at once
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ GPU acceleration enabled: {len(gpus)} GPU(s) found")
            print(f"   GPU devices: {[gpu.name for gpu in gpus]}")
        else:
            print("⚠️  No GPU found, using CPU")
    except Exception as e:
        print(f"⚠️  GPU configuration failed: {e}")
        print("   Falling back to CPU")

# Configure GPU at module import
configure_gpu()

class DLModels:
    def __init__(self, max_features=10000, max_length=200):
        self.max_features = max_features
        self.max_length = max_length
        self.tokenizer = Tokenizer(num_words=max_features)
        self.models = {}
        self.history = {}
    
    def prepare_sequences(self, texts, fit_tokenizer=True):
        """Convert texts to sequences"""
        if fit_tokenizer:
            self.tokenizer.fit_on_texts(texts)
        
        sequences = self.tokenizer.texts_to_sequences(texts)
        return pad_sequences(sequences, maxlen=self.max_length)
    
    def create_lstm_model(self):
        """Create LSTM model"""
        model = Sequential([
            Embedding(self.max_features, 128, input_length=self.max_length),
            LSTM(64, dropout=0.2, recurrent_dropout=0.2),
            Dense(32, activation='relu'),
            Dropout(0.5),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def create_cnn_model(self):
        """Create CNN model"""
        model = Sequential([
            Embedding(self.max_features, 128, input_length=self.max_length),
            Conv1D(128, 5, activation='relu'),
            GlobalMaxPooling1D(),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, model_name, X_train, X_test, y_train, y_test, epochs=10, batch_size=32):
        """Train a deep learning model"""
        if model_name == 'lstm':
            model = self.create_lstm_model()
        elif model_name == 'cnn':
            model = self.create_cnn_model()
        else:
            raise ValueError(f"Model {model_name} not supported")
        
        history = model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_test, y_test),
            verbose=1
        )
        
        self.models[model_name] = model
        self.history[model_name] = history
        
        return model, history
    
    def evaluate_model(self, model_name, X_test, y_test):
        """Evaluate a trained model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained")
        
        model = self.models[model_name]
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        
        return {
            'test_loss': test_loss,
            'test_accuracy': test_acc
        }
    
    def save_model(self, model_name, path):
        """Save a trained model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained")
        
        self.models[model_name].save(path)
    
    def load_model(self, path):
        """Load a trained model"""
        return tf.keras.models.load_model(path)

def train_dl_models(data_path):
    """Main function to train deep learning models"""
    from data_preprocessing import load_and_preprocess_data
    
    # Check available devices
    print("🔍 Checking available devices:")
    print(f"   TensorFlow version: {tf.__version__}")
    print(f"   Available devices: {tf.config.list_physical_devices()}")
    
    # Load and preprocess data
    df = load_and_preprocess_data(data_path)
    
    # Prepare data for DL models
    X = df['clean_text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Initialize DL models
    dl_models = DLModels()
    
    # Prepare sequences
    X_train_seq = dl_models.prepare_sequences(X_train, fit_tokenizer=True)
    X_test_seq = dl_models.prepare_sequences(X_test, fit_tokenizer=False)
    
    results = {}
    
    # Train LSTM
    print("Training LSTM model...")
    lstm_model, lstm_history = dl_models.train_model(
        'lstm', X_train_seq, X_test_seq, y_train, y_test
    )
    results['lstm'] = dl_models.evaluate_model('lstm', X_test_seq, y_test)
    
    # Train CNN
    print("Training CNN model...")
    cnn_model, cnn_history = dl_models.train_model(
        'cnn', X_train_seq, X_test_seq, y_train, y_test
    )
    results['cnn'] = dl_models.evaluate_model('cnn', X_test_seq, y_test)
    
    # Save models
    dl_models.save_model('lstm', 'models/lstm_model.h5')
    dl_models.save_model('cnn', 'models/cnn_model.h5')
    
    # Print results
    for model_name, result in results.items():
        print(f"{model_name.upper()} Test Accuracy: {result['test_accuracy']:.4f}")
    
    return results, dl_models