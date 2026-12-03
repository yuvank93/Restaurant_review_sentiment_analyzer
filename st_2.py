import streamlit as st
import pandas as pd
import joblib

# Load the pre-trained model
model = joblib.load("update_food_review_sentiment.pkl")

# Mapping for numerical predictions to sentiment labels
sentiment_map = {
    0: '👎 Negative 👎',
    1: '👌👍🏼 Positive 👍🏼👌'
}

# Page configuration
st.set_page_config(
    page_title="Restaurant Review Sentiment Analysis",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
    padding: 20px;
    font-family: 'Roboto', sans-serif;
}
.stButton>button {
    background: linear-gradient(90deg, #f97316, #ea580c);
    color: white;
    border-radius: 8px;
    padding: 10px 20px;
    border: none;
    font-weight: 600;
    transition: all 0.3s ease;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #ea580c, #d03801);
    transform: scale(1.03);
}
.stTextArea>div>textarea {
    border-radius: 8px;
    padding: 12px;
    border: 1px solid #d1d5db;
    background-color: #ffffff;
    font-size: 15px;
}
.stFileUploader>div {
    border-radius: 8px;
    border: 1px solid #d1d5db;
    background-color: #ffffff;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 8px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.08);
    margin-bottom: 20px;
    transition: all 0.3s ease;
}
.card:hover {
    box-shadow: 0 5px 16px rgba(0,0,0,0.12);
}
.header {
    background: linear-gradient(90deg, #f97316, #b91c1c);
    color: white;
    padding: 20px;
    border-radius: 8px;
    text-align: center;
    margin-bottom: 25px;
}
.stDataFrame {
    border-radius: 8px;
    overflow: hidden;
}
.sidebar .sidebar-content {
    background-color: #fef2f2;
    border-right: 1px solid #d1d5db;
}
.sentiment-positive {
    color: #16a34a;
    font-weight: bold;
}
.sentiment-negative {
    color: #dc2626;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="header">
    <h1>🍽️ Restaurant Review Sentiment Analyzer</h1>
    <p>Discover the sentiment behind restaurant reviews with precision!</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    try:
        st.image("sentiment_analysis_image.png", caption="Sentiment Analysis", use_container_width=True)
    except FileNotFoundError:
        st.warning("Image 'sentiment_analysis_image.png' not found. Please add it or remove this line.")
    st.header("📞 Contact")
    st.markdown("""
    - 📧 Email: uvchoudhary10@gmail.com
    - 📱 Phone: +91 82218 10861
    - 🌐 LinkedIn: www.linkedin.com/in/yuwank
    """)
    
    st.header("ℹ️ About")
    st.markdown("""
    Created by Yuwank Vijarniya, an aspiring Data Scientist passionate about leveraging AI to uncover insights from text data.
    """)

# Main content
col1, col2 = st.columns([3, 2])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📝 Single Review Analysis")
    
    review_input = st.text_area(
        "Enter Restaurant Review",
        placeholder="Enter your review (e.g., 'The pasta was divine, and the ambiance was cozy!' or 'Service was slow and food was bland.')",
        height=150,
        help="Input a restaurant review to analyze its sentiment."
    )
    
    if st.button("Analyze Sentiment", key="analyze_single"):
        if review_input.strip():
            try:
                prediction = model.predict([review_input])[0]
                confidence = model.predict_proba([review_input]).max()
                sentiment_label = sentiment_map.get(int(prediction), "Unknown")
                sentiment_class = f"sentiment-{sentiment_label.lower()}"
                st.markdown(f"""
                <p>Sentiment: <span class="{sentiment_class}">{sentiment_label}</span></p>
                <p>Confidence: {confidence:.2%}</p>
                """, unsafe_allow_html=True)
                if sentiment_label == "Positive":
                    st.balloons()
            except Exception as e:
                st.error(f"Error: {str(e)}")
        else:
            st.warning("Please enter a review to analyze.")
    st.markdown('</div>', unsafe_allow_html=True)
from io import BytesIO

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📂 Bulk Review Analysis")

    # Placeholder for dynamic content
    result_placeholder = st.empty()

    uploaded_file = st.file_uploader(
        "Upload File (CSV, Excel, TXT, JSON)",
        type=['csv', 'xlsx', 'xls', 'txt', 'json'],
        help="Upload a file with a single column of reviews."
    )

    if uploaded_file is not None:
        try:
            file_type = uploaded_file.name.split('.')[-1].lower()

            # Read file
            if file_type == 'csv':
                df = pd.read_csv(uploaded_file)
            elif file_type in ['xlsx', 'xls']:
                df = pd.read_excel(uploaded_file)
            elif file_type == 'txt':
                df = pd.read_csv(uploaded_file, header=None)
            elif file_type == 'json':
                df = pd.read_json(uploaded_file)
            else:
                st.error("Unsupported file format.")
                st.stop()

            # Ensure single column named Review
            if len(df.columns) == 1:
                df.columns = ['Review']
            else:
                df = df.iloc[:, [0]]
                df.columns = ['Review']

            st.dataframe(df, use_container_width=True)

            if st.button("Analyze Sentiments", key="analyze_bulk"):

                with st.spinner("Analyzing sentiments..."):

                    predictions = model.predict(df['Review'])
                    probabilities = model.predict_proba(df['Review'])

                    df['Sentiment'] = [
                        sentiment_map.get(int(pred), "Unknown")
                        for pred in predictions
                    ]

                    df['Confidence'] = probabilities.max(axis=1)
                    df['Confidence'] = df['Confidence'].apply(
                        lambda x: f"{x:.2%}"
                    )

                # Display inside placeholder (replaces previous content)
                with result_placeholder.container():
                    st.success("Analysis Complete ✅")
                    st.dataframe(
                        df[['Review', 'Sentiment', 'Confidence']],
                        use_container_width=True
                    )

                    # Download as Excel
                    output = BytesIO()
                    with pd.ExcelWriter(output) as writer:
                        df.to_excel(writer, index=False, sheet_name='Results')
                    output.seek(0)

                    st.download_button(
                        label="📥 Download Results (Excel)",
                        data=output,
                        file_name="sentiment_analysis_results.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )

        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="text-align: center; margin-top: 25px; color: #4b5563; font-size: 0.9em;">
    <p>Developed by Yuwank Vijarniya | © 2025 Restaurant Sentiment Analyzer</p>
</div>
""", unsafe_allow_html=True)