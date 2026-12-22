import json
import random
import re
from datetime import datetime, timezone

import streamlit as st
from transformers import pipeline

MODEL_ID = "mrm8488/bert-tiny-finetuned-sms-spam-detection"
MAX_CHARS = 512

LEGIT_POOL = [
    "Afternoon—are we still on for 3 PM at the library to go over the deck?",
    "Hey, I just pushed the updated slides to the shared folder before lecture.",
    "Can you confirm the venue for Thursday's study group? Happy to bring water.",
    "Invoice #408 is paid on our end. Let me know once the receipt clears.",
    "Running about ten minutes late for the call—starting right after this meeting.",
    "Thanks for sharing the notes from CSC331; the summary table is super clear.",
]

SPAM_POOL = [
    "Final notice: your account is suspended. Confirm your details at bit.ly/verify-now",
    "Congratulations! You have been selected for a ₦250,000 grant. Reply CLAIM now.",
    "URGENT: Unusual login detected. Enter your PIN and OTP at tinyurl.com/sec-check",
    "Flash clearance: 90% off luxury watches today only. Tap here to lock your voucher.",
    "Your parcel delivery failed due to missing address info. Pay fee: t.co/redelivery",
    "Work from home earning $500/day with zero experience. Message HR on WhatsApp now.",
]

RISK_CHECKS = [
    (r"(https?://|bit\.ly|tinyurl|t\.co/|goo\.gl|ow\.ly)", "Shortened or external link"),
    (r"\b(urgent|final notice|act now|immediately|suspended|expires)\b", "Urgency or threat framing"),
    (r"\b(pin|otp|password|cvv|verify|seed phrase|login)\b", "Credential or code request"),
    (r"\b(claim|winner|prize|bonus|grant|free|voucher|reward)\b", "Reward or payout lure"),
    (r"[₦$€£]\s?\d+|\b\d{3,}\s?(k|m)\b", "Monetary figure"),
]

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
        max-width: 700px;
        padding-top: 3.2rem;
        padding-bottom: 4rem;
      }

      .brand {
        font-size: 0.75rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #6B6A65;
        margin-bottom: 0.45rem;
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
        margin-bottom: 1.75rem;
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
        padding: 0.65rem 1.35rem !important;
        font-weight: 500 !important;
      }

      .verdict {
        margin-top: 1.4rem;
        padding: 1.25rem 1.4rem;
        border-radius: 12px;
        background: #FFFFFF;
        border: 1px solid #DCDAD2;
        border-left-width: 4px;
      }

      .verdict.spam { border-left-color: #B91C1C; }
      .verdict.safe { border-left-color: #15803D; }

      .verdict-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 1rem;
      }

      .verdict-title {
        font-size: 1.08rem;
        font-weight: 600;
        color: #141413;
        margin: 0;
      }

      .verdict-score {
        font-size: 0.9rem;
        font-weight: 500;
        color: #3F3E3A;
        white-space: nowrap;
      }

      .verdict-meta {
        font-size: 0.875rem;
        color: #6B6A65;
        margin-top: 0.45rem;
        line-height: 1.45;
      }

      .footer-note {
        margin-top: 2.75rem;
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


def _build_deck(pool: list[str], exclude: str | None = None) -> list[str]:
    deck = pool.copy()
    random.shuffle(deck)
    if exclude and len(deck) > 1 and deck[-1] == exclude:
        deck[0], deck[-1] = deck[-1], deck[0]
    return deck


def init_state() -> None:
    st.session_state.setdefault("message", "")
    st.session_state.setdefault("auto_score_sample", True)
    st.session_state.setdefault("trigger_check", False)
    st.session_state.setdefault("last_shown", {"legit": None, "spam": None})
    if "deck_legit" not in st.session_state:
        st.session_state["deck_legit"] = _build_deck(LEGIT_POOL)
    if "deck_spam" not in st.session_state:
        st.session_state["deck_spam"] = _build_deck(SPAM_POOL)


def draw_next_sample(kind: str) -> None:
    deck_key = f"deck_{kind}"
    pool = LEGIT_POOL if kind == "legit" else SPAM_POOL
    deck = st.session_state[deck_key]
    last = st.session_state["last_shown"][kind]

    if not deck:
        deck = _build_deck(pool, exclude=last)

    sample = deck.pop()
    if sample == last and len(pool) > 1:
        candidates = [s for s in pool if s != last]
        sample = random.choice(candidates)

    st.session_state[deck_key] = deck
    st.session_state["last_shown"][kind] = sample
    st.session_state["pending_message"] = sample
    if st.session_state.get("auto_score_sample", True):
        st.session_state["trigger_check"] = True


def clear_message() -> None:
    st.session_state["pending_message"] = ""
    st.session_state["trigger_check"] = False


def detect_signals(text: str) -> list[str]:
    signals = [
        label
        for pattern, label in RISK_CHECKS
        if re.search(pattern, text, flags=re.IGNORECASE)
    ]
    letters = [c for c in text if c.isalpha()]
    if letters and (sum(1 for c in letters if c.isupper()) / len(letters)) > 0.35 and len(letters) >= 12:
        signals.append("Excessive uppercase")
    return signals


def classify(text: str) -> tuple[bool, float, str]:
    clf = load_model()
    result = clf(text[:MAX_CHARS])[0]
    raw_label = str(result.get("label", "")).upper()
    is_spam = raw_label in {"LABEL_1", "SPAM"} or "SPAM" in raw_label
    score = min(max(float(result.get("score", 0.0)), 0.0), 1.0)
    return is_spam, score, raw_label


init_state()
if "pending_message" in st.session_state:
    st.session_state["message"] = st.session_state.pop("pending_message")

st.markdown('<div class="brand">Ahuvbethel</div>', unsafe_allow_html=True)
st.title("Spam Guard")
st.markdown(
    '<p class="lead">Screen SMS, DMs, or short messages for spam and phishing signals.</p>',
    unsafe_allow_html=True,
)

st.text_area(
    "Message",
    key="message",
    height=150,
    max_chars=MAX_CHARS,
    label_visibility="collapsed",
    placeholder="Paste a message to inspect…",
)

c_check, c_legit, c_spam, c_clear = st.columns([1.4, 1.15, 1.0, 0.85])
manual_check = c_check.button("Check message", type="primary", use_container_width=True)
c_legit.button("Try legitimate", use_container_width=True, on_click=draw_next_sample, args=("legit",))
c_spam.button("Try spam", use_container_width=True, on_click=draw_next_sample, args=("spam",))
c_clear.button("Clear", use_container_width=True, on_click=clear_message)

st.checkbox("Auto-check when loading a sample", key="auto_score_sample")

should_run = manual_check or st.session_state.pop("trigger_check", False)

if should_run:
    cleaned = re.sub(r"\s+", " ", st.session_state["message"]).strip()
    if not cleaned:
        st.caption("Enter a message or pick a sample first.")
    else:
        try:
            with st.spinner("Checking…"):
                is_spam, score, raw_label = classify(cleaned)

            signals = detect_signals(cleaned)
            tone = "spam" if is_spam else "safe"
            heading = "Likely spam" if is_spam else "Likely legitimate"
            confidence = f"{score * 100:.1f}% confidence"
            signal_line = (
                "Signals: " + ", ".join(signals)
                if signals
                else "No common urgency, link, or credential patterns detected."
            )

            st.markdown(
                f"""
                <div class="verdict {tone}">
                  <div class="verdict-row">
                    <p class="verdict-title">{heading}</p>
                    <span class="verdict-score">{confidence}</span>
                  </div>
                  <p class="verdict-meta">{signal_line}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            report = {
                "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "verdict": "SPAM" if is_spam else "NOT_SPAM",
                "confidence": round(score, 4),
                "signals": signals,
                "model": MODEL_ID,
            }

            with st.expander("Details & export"):
                st.write(f"Model: `{MODEL_ID}` · Raw label: `{raw_label}`")
                st.download_button(
                    "Download JSON report",
                    data=json.dumps(report, indent=2),
                    file_name="spam-guard-report.json",
                    mime="application/json",
                )
        except Exception:
            st.error("Unable to score this message right now. Please try again.")

st.markdown(
    '<p class="footer-note">Avoid pasting OTPs, PINs, passwords, or financial details. Automated checks can misclassify edge cases.</p>',
    unsafe_allow_html=True,
)
