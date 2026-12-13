import html
import re
from pathlib import Path

import joblib
import streamlit as st


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "final_offensive_classifier.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"


# =========================================================
# 2. TEXT PREPROCESSING
# Keep the original clean_tweet() function from Chapter 1
# =========================================================
def clean_tweet(text):
    # Convert the input to a string
    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Remove Twitter usernames
    text = re.sub(r'@\w+', ' ', text)

    # Keep hashtag text and remove the # symbol
    text = re.sub(r'#(\w+)', r'\1', text)

    # Remove special characters and punctuation
    text = re.sub(r'[^\w\s]', ' ', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# =========================================================
# 3. LOAD THE TRAINED MODEL AND TF-IDF VECTORIZER
# Do not fit or retrain the model
# =========================================================
@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}"
        )

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"TF-IDF file not found: {VECTORIZER_PATH.name}"
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


# =========================================================
# 4. APPLICATION INTERFACE
# =========================================================
st.set_page_config(
    page_title="Clearpost | Content Screening",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --bg: #070d20;
        --panel: #101b36;
        --line: rgba(151,177,255,.15);
        --text: #f3f6ff;
        --muted: #9aa9c8;
        --blue: #2875ff;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(35,85,220,.22), transparent 34rem),
            radial-gradient(ellipse at 10% 28%, rgba(15,119,219,.12), transparent 28rem),
            var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(7,13,32,.96); }
    .block-container {
        max-width: 1220px;
        padding-top: 2.6rem;
        padding-bottom: 2.5rem;
    }

    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: .35rem 0 1rem 0;
        margin: .2rem 0 1.7rem 0;
        border-bottom: 1px solid var(--line);
    }
    .brand {
        display: flex;
        align-items: center;
        gap: .65rem;
        color: #f5f7ff;
        font-family: 'Manrope', sans-serif;
        font-size: 1.12rem;
        font-weight: 800;
        letter-spacing: -.04em;
    }
    .brand-icon {
        width: 34px;
        height: 34px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 10px;
        color: white;
        background: linear-gradient(145deg, #258bff, #514bff);
        box-shadow: 0 5px 18px rgba(40,117,255,.3);
        font-size: 1.1rem;
    }
    .top-meta {
        color: #aebce0;
        font-size: .75rem;
        font-weight: 700;
        border: 1px solid var(--line);
        background: rgba(19,34,67,.72);
        border-radius: 999px;
        padding: .42rem .8rem;
    }
    .hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
        padding: .7rem 0 1.7rem 0;
    }
    .hero-copy { max-width: 760px; }
    .eyebrow {
        color: #65b9ff;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .15em;
        text-transform: uppercase;
        margin-bottom: .72rem;
    }
    .hero-title {
        font-family: 'Manrope', sans-serif;
        color: #f7f9ff;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.12;
        letter-spacing: -.06em;
        font-weight: 800;
        margin: 0 0 .8rem 0;
    }
    .hero-title span {
        background: linear-gradient(90deg, #45a3ff, #6c78ff);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .hero-description {
        color: #a7b5d3;
        font-size: .96rem;
        line-height: 1.7;
        max-width: 660px;
        margin: 0;
    }
    .hero-badge {
        flex: 0 0 auto;
        display: flex;
        align-items: center;
        gap: .65rem;
        padding: .75rem 1rem;
        color: #dceaff;
        font-size: .78rem;
        font-weight: 700;
        border: 1px solid rgba(92,151,255,.28);
        background: linear-gradient(135deg, rgba(24,53,112,.85), rgba(23,37,81,.75));
        border-radius: 13px;
    }
    .pulse {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #29d6a1;
        box-shadow: 0 0 0 5px rgba(41,214,161,.12);
    }
    .section-row {
        display: flex;
        align-items: end;
        justify-content: space-between;
        margin: .65rem 0 .8rem 0;
        gap: 1rem;
    }
    .section-title {
        color: #f2f5ff;
        font-family: 'Manrope', sans-serif;
        font-size: 1.18rem;
        font-weight: 800;
        letter-spacing: -.035em;
        margin: 0;
    }
    .section-subtitle {
        color: #8fa0c3;
        font-size: .82rem;
        margin-top: .22rem;
    }

    /* Style the actual Streamlit input block; avoid opening HTML divs
       around Streamlit widgets, because Streamlit renders each block separately. */
    [data-testid="stTextArea"] {
        background: linear-gradient(145deg, rgba(18,31,61,.98), rgba(13,24,49,.98));
        border: 1px solid rgba(137,166,255,.16);
        border-radius: 16px;
        padding: 1rem 1rem .75rem 1rem;
        box-shadow: 0 18px 45px rgba(0,0,0,.16);
    }
    [data-testid="stTextArea"] label {
        color: #dfe8ff !important;
        font-size: .84rem;
        font-weight: 700;
    }
    [data-testid="stTextArea"] textarea {
        color: #f2f6ff;
        background: #0a142b;
        border: 1px solid #26395f;
        border-radius: 12px;
        font-size: .94rem;
        line-height: 1.6;
        padding: .9rem 1rem;
        caret-color: #59a7ff;
    }
    [data-testid="stTextArea"] textarea::placeholder { color: #6f82a9; }
    [data-testid="stTextArea"] textarea:focus {
        border-color: #3989ff;
        box-shadow: 0 0 0 3px rgba(40,117,255,.13);
    }
    div.stButton > button[kind="primary"] {
        min-height: 2.85rem;
        color: white;
        font-weight: 700;
        border: 1px solid rgba(113,169,255,.4);
        border-radius: 11px;
        background: linear-gradient(100deg, #176be8, #454dff);
        box-shadow: 0 8px 22px rgba(35,91,230,.24);
        transition: all .16s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        border-color: rgba(160,197,255,.7);
        background: linear-gradient(100deg, #2580ff, #5b61ff);
        box-shadow: 0 10px 26px rgba(35,91,230,.32);
        transform: translateY(-1px);
    }

    .side-panel {
        min-height: 280px;
        border: 1px solid rgba(137,166,255,.16);
        border-radius: 17px;
        padding: 1.2rem;
        background:
            radial-gradient(circle at 100% 0%, rgba(48,105,240,.19), transparent 12rem),
            rgba(16,29,57,.88);
        box-shadow: 0 18px 45px rgba(0,0,0,.13);
    }
    .side-kicker {
        color: #71baff;
        font-size: .7rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: .8rem;
    }
    .side-title {
        color: #f2f6ff;
        font-family: 'Manrope', sans-serif;
        font-size: 1.05rem;
        font-weight: 800;
        line-height: 1.35;
        margin-bottom: .5rem;
    }
    .side-copy {
        color: #91a2c5;
        font-size: .8rem;
        line-height: 1.6;
        margin-bottom: 1.1rem;
    }
    .step {
        display: flex;
        align-items: center;
        gap: .65rem;
        color: #c5d1eb;
        font-size: .78rem;
        margin: .7rem 0;
    }
    .step-num {
        width: 24px;
        height: 24px;
        flex: 0 0 24px;
        border-radius: 8px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: #8dc4ff;
        background: rgba(48,117,255,.16);
        border: 1px solid rgba(91,151,255,.2);
        font-size: .7rem;
        font-weight: 800;
    }

    .result-panel {
        background: linear-gradient(145deg, rgba(18,31,61,.98), rgba(13,24,49,.98));
        border: 1px solid rgba(137,166,255,.17);
        border-radius: 18px;
        padding: 1.25rem 1.35rem;
        margin-top: 1.15rem;
        box-shadow: 0 15px 40px rgba(0,0,0,.16);
    }
    .result-kicker {
        color: #8fa4ce;
        font-size: .7rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin-bottom: .55rem;
    }
    .result-status {
        padding: .82rem 1rem;
        border-radius: 11px;
        font-size: .96rem;
        font-weight: 800;
        margin: .6rem 0 1.1rem 0;
    }
    .result-safe {
        color: #65e0b2;
        border: 1px solid rgba(61,207,155,.24);
        background: rgba(20,128,91,.14);
    }
    .result-risk {
        color: #ff8d9b;
        border: 1px solid rgba(255,104,126,.24);
        background: rgba(171,48,71,.15);
    }
    .prob-label { color: #91a2c5; font-size: .78rem; margin-bottom: .22rem; }
    .prob-value {
        color: #f4f7ff;
        font-family: 'Manrope', sans-serif;
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -.05em;
    }
    .prob-track {
        height: 8px;
        width: 100%;
        background: #253453;
        border-radius: 999px;
        overflow: hidden;
        margin: .75rem 0 .35rem 0;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #168bff, #625dff);
    }
    .result-note { color: #7e91b6; font-size: .75rem; line-height: 1.55; margin-top: .85rem; }
    [data-testid="stExpander"] {
        background: #101b36;
        border: 1px solid rgba(137,166,255,.16);
        border-radius: 11px;
        color: #dce6ff;
    }
    [data-testid="stExpander"] summary { color: #dce6ff; }
    [data-testid="stExpander"] p { color: #b7c5e1; }
    .char-count { color: #7f91b7; text-align: right; font-size: .74rem; padding-top: .55rem; }
    .footer {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        border-top: 1px solid var(--line);
        margin-top: 2.2rem;
        padding-top: .9rem;
        color: #7182a6;
        font-size: .72rem;
    }
    @media (max-width: 800px) {
        .hero { align-items: flex-start; flex-direction: column; }
        .hero-badge { margin-top: .2rem; }
        .footer { flex-direction: column; }
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="topbar">
        <div class="brand">
            <span class="brand-icon">✦</span>
            <span>clearpost</span>
        </div>
        <div class="top-meta">AI-POWERED CONTENT CHECK</div>
    </div>
    <div class="hero">
        <div class="hero-copy">
            <div class="eyebrow">A smarter way to review online content</div>
            <h1 class="hero-title">Check the content.<br><span>Shape better conversations.</span></h1>
            <p class="hero-description">
                A tool that helps identify offensive content in English tweets and comments.
                Enter text to get a screening result in seconds.
            </p>
        </div>
        <div class="hero-badge"><span class="pulse"></span> SYSTEM READY</div>
    </div>
    """,
    unsafe_allow_html=True
)

try:
    model, vectorizer = load_artifacts()
except Exception as error:
    st.error(f"Unable to load the model or TF-IDF vectorizer: {error}")
    st.info(
        "Please place both .pkl files in the same folder as app.py "
        "and make sure they have the expected filenames."
    )
    st.stop()

st.markdown(
    """
    <div class="section-row">
        <div>
            <div class="section-title">Content screening</div>
            <div class="section-subtitle">Enter the content you want to check below.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

input_col, guide_col = st.columns([1.65, 1], gap="medium")

with input_col:
    user_text = st.text_area(
        "Enter your content",
        placeholder="Paste a tweet or comment here...",
        height=205
    )

    button_col, count_col = st.columns([1.25, 1])
    with button_col:
        classify_clicked = st.button(
            "✦  Analyze Content",
            type="primary",
            use_container_width=True
        )
    with count_col:
        st.markdown(
            f'<div class="char-count">{len(user_text)} characters</div>',
            unsafe_allow_html=True
        )
    st.caption("English text only · The result is automatically predicted from the submitted content.")

with guide_col:
    st.markdown(
        """
        <div class="side-panel">
            <div class="side-kicker">HOW IT WORKS</div>
            <div class="side-title">A quick check in three steps.</div>
            <div class="side-copy">
                The tool analyzes the submitted text and estimates the likelihood that it contains offensive content.
            </div>
            <div class="step"><span class="step-num">01</span> Enter a tweet or comment</div>
            <div class="step"><span class="step-num">02</span> The system analyzes the content</div>
            <div class="step"><span class="step-num">03</span> View the predicted label and probabilities</div>
        </div>
        """,
        unsafe_allow_html=True
    )

if classify_clicked:
    if not user_text.strip():
        st.warning("Please enter some content before running the analysis.")
    else:
        cleaned_text = clean_tweet(user_text)

        if not cleaned_text:
            st.warning("No text remains after preprocessing.")
        else:
            # Transform the text using the saved TF-IDF vectorizer; do not fit it again
            text_tfidf = vectorizer.transform([cleaned_text])

            # Predict the class label
            prediction = int(model.predict(text_tfidf)[0])

            # Retrieve the probability corresponding to class 1 in classes_
            probabilities = model.predict_proba(text_tfidf)[0]
            class_positions = list(model.classes_)

            if 1 not in class_positions:
                st.error("Class 1 was not found in the model.")
                st.stop()

            offensive_probability = float(
                probabilities[class_positions.index(1)]
            )
            non_offensive_probability = 1 - offensive_probability

            if prediction == 1:
                result_status_html = (
                    '<div class="result-status result-risk">'
                    '⚠ &nbsp; Offensive Content Detected</div>'
                )
            else:
                result_status_html = (
                    '<div class="result-status result-safe">'
                    '✓ &nbsp; Non-offensive Content</div>'
                )

            result_html = f"""
            <div class="result-panel">
                <div class="result-kicker">ANALYSIS RESULT</div>
                {result_status_html}
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:2rem;">
                    <div>
                        <div class="prob-label">Offensive Probability</div>
                        <div class="prob-value">{offensive_probability * 100:.2f}%</div>
                    </div>
                    <div>
                        <div class="prob-label">Non-offensive Probability</div>
                        <div class="prob-value">{non_offensive_probability * 100:.2f}%</div>
                    </div>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width:{offensive_probability * 100:.2f}%;"></div>
                </div>
                <div class="prob-label">Offensive Probability</div>
            </div>
            """
            st.markdown(result_html, unsafe_allow_html=True)

            with st.expander("View Preprocessed Text"):
                st.write(cleaned_text)

            st.markdown(
                '<div class="result-note">Note: These probabilities are model estimates and should not be treated as an absolute measure of how offensive the text is.</div>',
                unsafe_allow_html=True
            )

st.markdown(
    """
    <div class="footer">
        <span>© Clearpost · Content Screening</span>
        <span>AI-Assisted Text Classification</span>
    </div>
    """,
    unsafe_allow_html=True
)
