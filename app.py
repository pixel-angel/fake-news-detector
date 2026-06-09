import streamlit as st
import pickle

# ---------------------------
# Page Config
# ---------------------------

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# ---------------------------
# Custom CSS
# ---------------------------

st.markdown("""
<style>

.main {
    padding-top: 2rem;
}

.block-container {
    max-width: 900px;
}

h1 {
    text-align: center;
}

.stTextArea textarea {
    border-radius: 12px;
    font-size: 16px;
}

.result-card {
    padding: 20px;
    border-radius: 12px;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: gray;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# Load Model
# ---------------------------

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------------------
# Header
# ---------------------------

st.title("📰 Fake News Detector")

st.caption(
    "Machine Learning powered news classification using TF-IDF and Passive Aggressive Classification."
)

# ---------------------------
# Input
# ---------------------------

article = st.text_area(
    "Article Text",
    height=300,
    placeholder="Paste a news article here..."
)

# ---------------------------
# Analyze Button
# ---------------------------

if st.button("Analyze", use_container_width=True):

    if not article.strip():
        st.warning("Please enter some text.")
        st.stop()

    vec = vectorizer.transform([article])

    prediction = model.predict(vec)[0]

    word_count = len(article.split())

    st.divider()

    st.metric("Words", word_count)

    st.divider()

    if prediction == 1:

        st.success(
            "✅ Prediction: REAL NEWS"
        )


    else:

        st.error(
            "🚨 Prediction: FAKE NEWS"
        )
# ---------------------------
# Footer
# ---------------------------

st.markdown(
    """
    <div class='footer'>
    Built with Streamlit • TF-IDF • Passive Aggressive Classifier
    </div>
    """,
    unsafe_allow_html=True
)