import streamlit as st
import pickle
import json
import re
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Jazba — Roman Urdu Sentiment Analyzer",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================================================
# LOAD MODEL ARTIFACTS (cached so it only loads once)
# ============================================================
@st.cache_resource
def load_artifacts():
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    with open("config.json", "r") as f:
        config = json.load(f)
    model = tf.keras.models.load_model("bilstm_model.keras")
    return tokenizer, label_encoder, config, model

tokenizer, label_encoder, config, model = load_artifacts()
MAX_LENGTH = config["max_length"]

# ============================================================
# TEXT CLEANING (same logic used during training)
# ============================================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[@#]', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_sentiment(sentence):
    cleaned = clean_text(sentence)
    if cleaned == "":
        return None, None
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LENGTH, padding='post', truncating='post')
    probs = model.predict(padded, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    label = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(np.max(probs))
    all_probs = {
        label_encoder.inverse_transform([i])[0]: float(probs[i])
        for i in range(len(probs))
    }
    return label, confidence, all_probs

# ============================================================
# STYLING
# ============================================================
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stTextArea textarea {
        font-size: 17px;
        border-radius: 12px;
        border: 1.5px solid #333;
    }
    .result-card {
        padding: 28px;
        border-radius: 16px;
        margin-top: 20px;
        text-align: center;
        animation: fadeIn 0.4s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .positive-card {
        background: linear-gradient(135deg, #1b4332, #2d6a4f);
        border: 1px solid #40916c;
    }
    .negative-card {
        background: linear-gradient(135deg, #4a0e0e, #7a1f1f);
        border: 1px solid #a83232;
    }
    .neutral-card {
        background: linear-gradient(135deg, #2b2d42, #40415a);
        border: 1px solid #565875;
    }
    .sentiment-label {
        font-size: 28px;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .confidence-text {
        font-size: 14px;
        opacity: 0.85;
    }
    .example-chip {
        display: inline-block;
        padding: 6px 14px;
        margin: 4px;
        border-radius: 20px;
        background-color: #1c1f26;
        border: 1px solid #333;
        font-size: 13px;
        cursor: pointer;
    }
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================
st.markdown("<h1 style='text-align:center; margin-bottom:0;'>💬 Jazba</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#9aa0ac; font-size:16px; margin-top:4px;'>"
    "Roman Urdu Sentiment Analyzer</p>",
    unsafe_allow_html=True
)
st.write("")

# ============================================================
# INPUT
# ============================================================
default_text = st.session_state.get("example_text", "")

user_input = st.text_area(
    "Enter Roman Urdu text",
    value=default_text,
    placeholder="e.g. yeh movie boht acha tha maza aya...",
    height=120,
    label_visibility="collapsed"
)

col1, col2 = st.columns([1, 1])
with col1:
    analyze_clicked = st.button("Analyze Sentiment", use_container_width=True, type="primary")
with col2:
    clear_clicked = st.button("Clear", use_container_width=True)

if clear_clicked:
    st.session_state["example_text"] = ""
    st.rerun()

# ============================================================
# EXAMPLE CHIPS
# ============================================================
st.markdown("<p style='color:#777; font-size:13px; margin-top:18px;'>Try an example:</p>", unsafe_allow_html=True)
examples = [
    "yeh movie boht acha tha maza aya",
    "bilkul bakwas tha waqt zaya hua",
    "theek hai kuch khas nahi",
]
ex_cols = st.columns(len(examples))
for i, ex in enumerate(examples):
    with ex_cols[i]:
        if st.button(ex, key=f"ex_{i}", use_container_width=True):
            st.session_state["example_text"] = ex
            st.rerun()

# ============================================================
# RESULT
# ============================================================
if analyze_clicked:
    if not user_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing..."):
            result = predict_sentiment(user_input)

        if result[0] is None:
            st.warning("Couldn't extract meaningful text from your input — please try rephrasing.")
        else:
            label, confidence, all_probs = result

            icon_map = {"Positive": "😊", "Negative": "😞", "Neutral": "😐"}
            card_class_map = {
                "Positive": "positive-card",
                "Negative": "negative-card",
                "Neutral": "neutral-card"
            }

            st.markdown(f"""
                <div class="result-card {card_class_map[label]}">
                    <div style="font-size:44px;">{icon_map[label]}</div>
                    <div class="sentiment-label">{label}</div>
                    <div class="confidence-text">Confidence: {confidence*100:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)

            with st.expander("View detailed breakdown"):
                for sentiment, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
                    st.write(f"**{sentiment}**")
                    st.progress(prob)
                    st.caption(f"{prob*100:.1f}%")

# ============================================================
# FOOTER
# ============================================================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#555; font-size:12px;'>"
    "Understands informal Roman Urdu &amp; code-mixed text</p>",
    unsafe_allow_html=True
)
