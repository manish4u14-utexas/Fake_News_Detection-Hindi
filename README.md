# Hindi Fake News Detection System

A machine learning and deep learning based system for detecting fake news in Hindi language.

## Project Overview

This project implements multiple approaches to detect fake news in Hindi text:
- Traditional Machine Learning models (Logistic Regression, SVM, Random Forest)
- Deep Learning models (LSTM, CNN)
- Text preprocessing specifically designed for Hindi language

## Features

- **Hindi Text Preprocessing**: Specialized preprocessing for Devanagari script
- **Multiple Models**: Both ML and DL approaches for comparison
- **TF-IDF Vectorization**: Advanced feature extraction for Hindi text
- **Model Evaluation**: Comprehensive performance metrics and visualization
- **Web Interface**: Streamlit-based web app for easy testing
- **GPU Support**: Optimized for Mac GPU acceleration
- **Easy to Use**: Simple API for prediction on new text

## Project Structure

```
├── src/                    # Source code
│   ├── data_preprocessing.py   # Text preprocessing utilities
│   ├── feature_extraction.py  # TF-IDF and other feature extraction
│   ├── ml_models.py           # Traditional ML models
│   ├── dl_models.py           # Deep learning models
│   ├── evaluation.py          # Model evaluation utilities
│   └── predict.py             # Prediction interface
├── data/                   # Data directory
├── models/                 # Saved models
├── notebooks/             # Jupyter notebooks
├── config/                # Configuration files
├── tests/                 # Unit tests
├── docs/                  # Documentation
├── app.py                 # Streamlit web application
├── train.py              # Main training script
├── check_best_model.py   # Model comparison utility
├── requirements.txt      # Dependencies
└── README.md            # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/manish4u14-utexas/Fake_News_Detection-Hindi.git
cd Fake_News_Detection-Hindi
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

1. **Train all models:**
```bash
python train.py
```

2. **Run web application:**
```bash
streamlit run app.py
```

3. **Check best performing model:**
```bash
python check_best_model.py
```

### Training Models

```python
from src.ml_models import train_ml_models
from src.dl_models import train_dl_models

# Train traditional ML models
ml_results = train_ml_models('data/dataset-merged.csv')

# Train deep learning models
dl_results = train_dl_models('data/dataset-merged.csv')
```

### Making Predictions

```python
from src.predict import FakeNewsPredictor

# Using ML model
predictor = FakeNewsPredictor(
    model_path='models/best_ml_model.pkl',
    vectorizer_path='models/tfidf_vectorizer.pkl',
    model_type='ml'
)

# Using DL model
predictor = FakeNewsPredictor(
    model_path='models/lstm_model.h5',
    model_type='dl'
)

result = predictor.predict("यह एक परीक्षण समाचार है")
print(f"Prediction: {result['label']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Dataset

The project uses a Hindi fake news dataset with the following structure:
- `text`: Hindi news article text
- `label`: 0 for real news, 1 for fake news
- `wcount`: Word count of the article

## Requirements

- Python 3.8+
- TensorFlow 2.13+ (for GPU support on Mac)
- Streamlit (for web interface)
- See `requirements.txt` for complete list

## Troubleshooting

### Mac GPU Issues
If you encounter GPU detection issues on Mac:
```bash
pip install tensorflow-metal
export OMP_NUM_THREADS=1
```

### Memory Issues
For large datasets, consider reducing batch size in config files.

### TensorFlow Threading Issues
```bash
export TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=1
```

## Model Performance

### Performance Comparison
![Model Comparison](docs/model_comparison.png)

### Best Model Confusion Matrix
![Confusion Matrix](docs/confusion_matrix.png)

### Training History (LSTM)
![Training History](docs/lstm_training_history.png)

| Model | Accuracy | Type | Features |
|-------|----------|------|----------|
| Random Forest | 76.5% | ML | TF-IDF |
| Logistic Regression | 74.8% | ML | TF-IDF |
| SVM | TBD | ML | TF-IDF |
| Naive Bayes | TBD | ML | TF-IDF |
| LSTM | TBD | DL | Word Embeddings |
| CNN | TBD | DL | Word Embeddings |

*Note: Update with actual results after training*

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Hindi stopwords library
- Indic NLP Library for Hindi text processing
- Scikit-learn for machine learning algorithms
- TensorFlow/Keras for deep learning models