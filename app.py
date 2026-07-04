import streamlit as st
import pandas as pd
from transformers import pipeline
from collections import Counter
import re
import matplotlib.pyplot as plt
from wordcloud import WordCloud

st.set_page_config(page_title="AI Review Analyzer", layout="wide")

# ---------- Load the pretrained AI model (only happens once, cached) ----------
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

sentiment_model = load_model()

# ---------- Simple stopword list so keyword extraction ignores common filler words ----------
STOPWORDS = set("""a an the is are was were be been being have has had do does did
will would shall should can could may might must this that these those i you he she it we they
my your his her its our their and or but if of in on at to for with as by from up down out off over under
again further then once here there when where why how all any both each few more most other some such no nor
not only own same so than too very just also product item order buy bought using use used it's its""".split())


def extract_keywords(text, top_n=10):
    """Pulls out the most frequent meaningful words from a block of text."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    words = [w for w in words if w not in STOPWORDS and len(w) > 2]
    freq = Counter(words)
    return freq.most_common(top_n)


# ---------- App layout ----------
st.title("🛒 AI-Powered Product Review Analyzer")
st.write(
    "Paste product reviews or upload a CSV to instantly get sentiment scores "
    "and the key themes customers are talking about."
)

tab1, tab2 = st.tabs(["Paste Reviews", "Upload CSV"])

reviews = []

with tab1:
    text_input = st.text_area(
        "Paste one review per line",
        height=200,
        placeholder="Battery drains too fast.\nCamera quality is amazing!\nDelivery was late but packaging was great.",
    )
    if text_input:
        reviews = [line.strip() for line in text_input.split("\n") if line.strip()]

with tab2:
    uploaded = st.file_uploader("Upload a CSV with a 'review' column", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        if "review" in df.columns:
            reviews = df["review"].dropna().astype(str).tolist()
        else:
            st.error("Your CSV must have a column named 'review'.")

# ---------- Run analysis ----------
if reviews:
    if st.button("Analyze Reviews", type="primary"):
        with st.spinner("Analyzing with AI model..."):
            results = sentiment_model(reviews)

        df_results = pd.DataFrame(
            {
                "review": reviews,
                "sentiment": [r["label"] for r in results],
                "confidence": [round(r["score"], 3) for r in results],
            }
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Sentiment Breakdown")
            counts = df_results["sentiment"].value_counts()
            fig, ax = plt.subplots()
            colors = ["#2ecc71" if label == "POSITIVE" else "#e74c3c" for label in counts.index]
            ax.bar(counts.index, counts.values, color=colors)
            ax.set_ylabel("Number of Reviews")
            st.pyplot(fig)

            pos_pct = (df_results["sentiment"] == "POSITIVE").mean() * 100
            st.metric("Positive Reviews", f"{pos_pct:.1f}%")

        keywords = []
        with col2:
            st.subheader("Top Themes / Keywords")
            all_text = " ".join(reviews)
            keywords = extract_keywords(all_text)
            if keywords:
                wc = WordCloud(width=500, height=300, background_color="white").generate_from_frequencies(
                    dict(keywords)
                )
                fig2, ax2 = plt.subplots()
                ax2.imshow(wc, interpolation="bilinear")
                ax2.axis("off")
                st.pyplot(fig2)

        st.subheader("Detailed Results")
        st.dataframe(df_results, use_container_width=True)

        st.subheader("📋 Auto-Generated Summary")
        top_kw = ", ".join([k for k, _ in keywords[:5]]) if keywords else "N/A"
        st.info(
            f"Out of {len(reviews)} reviews, {pos_pct:.1f}% are positive. "
            f"The most discussed aspects are: {top_kw}."
        )
else:
    st.info("Paste some reviews above, or upload the included sample_reviews.csv to try it out.")
