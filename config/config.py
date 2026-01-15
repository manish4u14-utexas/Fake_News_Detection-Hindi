"""
Configuration settings for Hindi fake news detection
"""

# Data settings
DATA_CONFIG = {
    'dataset_path': 'data/dataset-merged.csv',
    'test_size': 0.2,
    'random_state': 42,
    'text_column': 'text',
    'label_column': 'label'
}

# Feature extraction settings
FEATURE_CONFIG = {
    'max_features': 5000,
    'tfidf_params': {
        'max_features': 5000,
        'ngram_range': (1, 1),
        'min_df': 1,
        'max_df': 0.95
    }
}

# Machine Learning model settings
ML_CONFIG = {
    'logistic_regression': {
        'max_iter': 1000,
        'random_state': 42
    },
    'svm': {
        'kernel': 'linear',
        'random_state': 42
    },
    'random_forest': {
        'n_estimators': 100,
        'random_state': 42
    },
    'naive_bayes': {}
}

# Deep Learning model settings
DL_CONFIG = {
    'max_features': 10000,
    'max_length': 200,
    'embedding_dim': 128,
    'lstm_units': 64,
    'cnn_filters': 128,
    'cnn_kernel_size': 5,
    'dense_units': 32,
    'dropout_rate': 0.5,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 10
}

# Model paths
MODEL_PATHS = {
    'tfidf_vectorizer': 'models/tfidf_vectorizer.pkl',
    'best_ml_model': 'models/best_ml_model.pkl',
    'lstm_model': 'models/lstm_model.h5',
    'cnn_model': 'models/cnn_model.h5'
}

# Evaluation settings
EVAL_CONFIG = {
    'save_plots': True,
    'plot_dir': 'docs/',
    'report_path': 'docs/evaluation_report.csv'
}