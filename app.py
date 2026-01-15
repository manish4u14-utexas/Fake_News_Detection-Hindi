"""
Simple web interface for Hindi fake news detection
"""
import streamlit as st
import sys
sys.path.append('src')

from predict import FakeNewsPredictor
import os

# Page configuration
st.set_page_config(
    page_title="Hindi Fake News Detector",
    page_icon="📰",
    layout="wide"
)

# Title and description
st.title("🔍 Hindi Fake News Detection System")
st.markdown("---")
st.write("Enter Hindi text to check if it's fake news or real news.")

# Load model
@st.cache_resource
def load_model():
    try:
        predictor = FakeNewsPredictor(
            model_path='models/best_ml_model.pkl',
            vectorizer_path='models/tfidf_vectorizer.pkl',
            model_type='ml'
        )
        return predictor
    except FileNotFoundError:
        return None

# Main interface
def main():
    predictor = load_model()
    
    if predictor is None:
        st.error("❌ Model not found! Please train the models first by running `python train.py`")
        return
    
    # Input section
    st.subheader("📝 Enter News Text")
    
    # Text input options
    input_method = st.radio(
        "Choose input method:",
        ["Type text", "Upload file"]
    )
    
    text_input = ""
    
    if input_method == "Type text":
        text_input = st.text_area(
            "Enter Hindi news text:",
            height=150,
            placeholder="यहाँ अपना समाचार टेक्स्ट लिखें..."
        )
    
    elif input_method == "Upload file":
        uploaded_file = st.file_uploader(
            "Upload a text file",
            type=['txt']
        )
        if uploaded_file is not None:
            text_input = str(uploaded_file.read(), "utf-8")
            st.text_area("File content:", text_input, height=150)
    
    # Prediction section
    if st.button("🔍 Analyze News", type="primary"):
        if text_input.strip():
            with st.spinner("Analyzing..."):
                try:
                    result = predictor.predict(text_input)
                    
                    # Display results
                    st.subheader("📊 Analysis Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if result['label'] == 'Real':
                            st.success(f"✅ **{result['label']} News**")
                        else:
                            st.error(f"❌ **{result['label']} News**")
                    
                    with col2:
                        st.metric(
                            "Confidence",
                            f"{result['confidence']:.2%}"
                        )
                    
                    # Probability breakdown
                    if 'probabilities' in result:
                        st.subheader("📈 Probability Breakdown")
                        
                        prob_col1, prob_col2 = st.columns(2)
                        
                        with prob_col1:
                            st.metric(
                                "Real News Probability",
                                f"{result['probabilities']['Real']:.2%}"
                            )
                        
                        with prob_col2:
                            st.metric(
                                "Fake News Probability",
                                f"{result['probabilities']['Fake']:.2%}"
                            )
                    
                    # Additional information
                    with st.expander("ℹ️ How it works"):
                        st.write("""
                        This system uses machine learning to analyze Hindi text and determine 
                        if it's likely to be fake news or real news. The model was trained on 
                        a dataset of Hindi news articles and uses:
                        
                        - **Text Preprocessing**: Cleaning and normalizing Hindi text
                        - **Feature Extraction**: TF-IDF vectorization for text features
                        - **Classification**: Machine learning algorithms for prediction
                        
                        **Note**: This is a research tool and should not be the sole basis 
                        for determining news authenticity.
                        """)
                
                except Exception as e:
                    st.error(f"Error during analysis: {str(e)}")
        
        else:
            st.warning("⚠️ Please enter some text to analyze.")
    
    # Sidebar with information
    with st.sidebar:
        st.header("ℹ️ About")
        st.write("""
        This Hindi Fake News Detection System uses machine learning 
        to analyze news text and predict whether it's likely to be 
        fake or real.
        """)
        
        st.header("📊 Model Information")
        if predictor:
            st.success("✅ Model loaded successfully")
            st.write("**Model Type**: Machine Learning")
            st.write("**Features**: TF-IDF Vectorization")
        else:
            st.error("❌ Model not loaded")
        
        st.header("🔧 Usage Tips")
        st.write("""
        - Enter complete news articles for best results
        - The system works best with formal Hindi text
        - Longer texts generally provide more accurate predictions
        """)

if __name__ == "__main__":
    main()