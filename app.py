import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="Spam Classifier · Ahuvbethel",
    page_icon="✦",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container { max-width: 1020px; padding-top: 2.2rem; padding-bottom: 3rem; }
      .studio-eyebrow {
        font-size: 0.72rem; letter-spacing: 0.16em; text-transform: uppercase;
        color: #6B7280; font-weight: 600; margin-bottom: 0.35rem;
      }
      .studio-title {
        font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em;
        color: #111827; margin: 0 0 0.35rem 0; line-height: 1.15;
      }
      .studio-sub { color: #4B5563; font-size: 1rem; margin-bottom: 1.25rem; }
      .pill {
        display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
        background: #EEF2FF; color: #1E3A8A; font-size: 0.78rem; font-weight: 600;
      }
      div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #E5E7EB;
        border-radius: 14px; padding: 0.85rem 1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLES = {
    "Legit SMS": "Hey, are we still meeting at the library at 2 PM to review the slides?",
    "Promo": "Flash sale: 30% off annual workspace plans this weekend only.",
    "Scam Bait": "URGENT: Your account is suspended. Verify your PIN now at bit.ly/claim-now",
}

if "draft_message" not in st.session_state:
    st.session_state.draft_message = ""

@st.cache_resource
def load_classifier():
    return pipeline(
        "text-classification",
        model="mrm8488/bert-tiny-finetuned-sms-spam-detection",
    )

with st.sidebar:
    st.markdown("### Quick Samples")
    for label, text in SAMPLES.items():
        if st.button(label, use_container_width=True):
            st.session_state.draft_message = text
    st.divider()
    st.caption("Model: `mrm8488/bert-tiny-finetuned-sms-spam-detection`")
    st.caption("Best for short SMS and chat messages.")

st.markdown('<div class="studio-eyebrow">Ahuvbethel Studio · 01 / 04</div>', unsafe_allow_html=True)
st.markdown('<h1 class="studio-title">Spam Message Classifier</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="studio-sub">Screen messages for spam signals with confidence scoring. '
    '<span class="pill">Pretrained Pipeline</span></p>',
    unsafe_allow_html=True,
)

with st.container(border=True):
    message = st.text_area(
        "Message to inspect",
        key="draft_message",
        height=150,
        placeholder="Paste an SMS, DM, or email snippet...",
    )
    analyze = st.button("Classify Message", type="primary")

if analyze:
    if not message.strip():
        st.warning("Paste a message or pick a sample from the sidebar first.")
    else:
        try:
            classifier = load_classifier()
            with st.spinner("Scoring message semantics..."):
                pred = classifier(message[:512])[0]
            raw_label = str(pred.get("label", "")).upper()
            is_spam = "1" in raw_label or "SPAM" in raw_label
            verdict = "SPAM" if is_spam else "NOT SPAM"
            confidence = round(float(pred["score"]) * 100, 1)

            c1, c2, c3 = st.columns(3)
            c1.metric("Verdict", verdict)
            c2.metric("Confidence", f"{confidence}%")
            c3.metric("Raw Label", pred.get("label", "N/A"))

            with st.container(border=True):
                if is_spam:
                    st.error(f"Flagged as **SPAM** ({confidence}% confidence).")
                else:
                    st.success(f"Looks like **NOT SPAM** ({confidence}% confidence).")
                st.progress(min(max(float(pred["score"]), 0.0), 1.0))
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
