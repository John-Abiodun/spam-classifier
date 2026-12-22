import re
import streamlit as st
from transformers import pipeline

MODEL_ID = "mrm8488/bert-tiny-finetuned-sms-spam-detection"
MAX_CHARS = 512

LEGIT_SAMPLE = "Afternoon—are we still on for 3 PM at the library to go over the deck?"
SPAM_SAMPLE = "Final notice: your account is suspended. Confirm your details at bit.ly/verify-now"

st.set_page_config(
    page_title="Spam Guard",
    page_icon="·",
    layout="centered",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

      html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      }

      .stApp {
        background: #F6F5F1;
        color: #141413;
      }

      .block-container {
        max-width: 680px;
        padding-top: 3.5rem;
        padding-bottom: 4rem;
      }

      .brand {
        font-size: 0.75rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #6B6A65;
        margin-bottom: 0.5rem;
      }

      h1 {
        font-size: 2rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.025em !important;
        margin-bottom: 0.35rem !important;
        color: #141413 !important;
      }

      .lead {
        font-size: 1rem;
        color: #575652;
        margin-bottom: 2rem;
        line-height: 1.5;
      }

      .stTextArea textarea {
        background: #FFFFFF !important;
        border: 1px solid #DCDAD2 !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        font-size: 0.98rem !important;
        line-height: 1.55 !important;
        color: #141413 !important;
      }

      .stTextArea textarea:focus {
        border-color: #141413 !important;
        box-shadow: none !important;
      }

      .stButton > button[kind="primary"] {
        background: #141413 !important;
        color: #F6F5F1 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.65rem 1.4rem !important;
        font-weight: 500 !important;
      }

      .verdict {
        margin-top: 1.5rem;
        padding: 1.25rem 1.4rem;
        border-radius: 12px;
        background: #FFFFFF;
        border: 1px solid #DCDAD2;
        border-left-width: 4px;
      }

      .verdict.spam { border-left-color: #B91C1C; }
      .verdict.safe { border-left-color: #15803D; }

      .verdict-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #141413;
        margin: 0;
      }

      .verdict-meta {
        font-size: 0.875rem;
        color: #6B6A65;
        margin-top: 0.25rem;
      }

      .footer-note {
        margin-top: 3rem;
        font-size: 0.8rem;
        color: #7A7872;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model():
    return pipeline("text-classification", model=MODEL_ID)


def classify(text: str) -> tuple[bool, float, str]:
    clf = load_model()
    result = clf(text[:MAX_CHARS])[0]
    raw_label = str(result.get("label", "")).upper()
    is_spam = raw_label in {"LABEL_1", "SPAM"} or "SPAM" in raw_label
    score = min(max(float(result.get("score", 0.0)), 0.0), 1.0)
    return is_spam, score, raw_label


def queue_sample(text: str) -> None:
    st.session_state["pending_message"] = text


if "message" not in st.session_state:
    st.session_state["message"] = ""
if "pending_message" in st.session_state:
    st.session_state["message"] = st.session_state.pop("pending_message")

st.markdown('<div class="brand">Ahuvbethel</div>', unsafe_allow_html=True)
st.title("Spam Guard")
st.markdown(
    '<p class="lead">Paste a message to check whether it reads like spam or legitimate correspondence.</p>',
    unsafe_allow_html=True,
)

message = st.text_area(
    "Message",
    key="message",
    height=150,
    max_chars=MAX_CHARS,
    label_visibility="collapsed",
    placeholder="Paste an SMS, DM, or email snippet…",
)

col_run, col_samples = st.columns([1, 3], vertical_alignment="center")
with col_run:
    submitted = st.button("Check message", type="primary")
with col_samples:
    s1, s2 = st.columns(2)
    s1.button("Try legitimate", use_container_width=True, on_click=queue_sample, args=(LEGIT_SAMPLE,))
    s2.button("Try spam", use_container_width=True, on_click=queue_sample, args=(SPAM_SAMPLE,))

if submitted:
    cleaned = re.sub(r"\s+", " ", message).strip()
    if not cleaned:
        st.caption("Enter a message first.")
    else:
        try:
            with st.spinner("Checking…"):
                is_spam, score, raw_label = classify(cleaned)

            tone = "spam" if is_spam else "safe"
            heading = "Likely spam" if is_spam else "Likely legitimate"
            confidence = f"{score * 100:.1f}% confidence"

            st.markdown(
                f"""
                <div class="verdict {tone}">
                  <p class="verdict-title">{heading}</p>
                  <p class="verdict-meta">{confidence}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("Model details"):
                st.write(f"Model: `{MODEL_ID}`")
                st.write(f"Raw label: `{raw_label}`")
                st.write(f"Characters scored: {len(cleaned)} / {MAX_CHARS}")
        except Exception:
            st.error("Unable to score this message right now. Please try again.")

st.markdown(
    '<p class="footer-note">Avoid pasting codes, passwords, or financial details. Automated checks can misclassify edge cases.</p>',
    unsafe_allow_html=True,
)
