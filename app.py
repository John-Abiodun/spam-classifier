import json
import re
from datetime import datetime, timezone

import streamlit as st
from transformers import pipeline

MODEL_ID = "mrm8488/bert-tiny-finetuned-sms-spam-detection"
MAX_INPUT_CHARS = 2000
MAX_MODEL_CHARS = 512
MAX_HISTORY = 8

st.set_page_config(
    page_title="Spam Guard · Message Classifier",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

      html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
      }

      .stApp {
        background:
          radial-gradient(circle at 12% 8%, rgba(30, 58, 138, 0.07), transparent 42%),
          radial-gradient(circle at 88% 14%, rgba(15, 118, 110, 0.06), transparent 38%),
          #F6F5F1;
      }

      .block-container {
        max-width: 1060px;
        padding-top: 2rem;
        padding-bottom: 3rem;
      }

      [data-testid="stSidebar"] {
        background: #FAF9F6;
        border-right: 1px solid rgba(17, 24, 39, 0.08);
      }

      .masthead {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid rgba(17, 24, 39, 0.09);
        border-radius: 20px;
        padding: 1.6rem 1.9rem;
        margin-bottom: 1.25rem;
      }

      .eyebrow {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: #52525B;
        margin-bottom: 0.4rem;
      }

      .hero-title {
        font-family: 'Instrument Serif', Georgia, serif;
        font-size: clamp(2rem, 3.8vw, 2.85rem);
        font-weight: 400;
        line-height: 1.06;
        color: #111827;
        margin: 0 0 0.45rem 0;
      }

      .hero-copy {
        color: #4B5563;
        font-size: 0.96rem;
        max-width: 64ch;
        margin: 0 0 0.85rem 0;
      }

      .chip-row { display: flex; flex-wrap: wrap; gap: 0.45rem; }
      .chip {
        font-size: 0.73rem;
        font-weight: 600;
        padding: 0.25rem 0.68rem;
        border-radius: 999px;
        border: 1px solid rgba(17, 24, 39, 0.12);
        background: #FFFFFF;
        color: #1F2937;
      }
      .chip.accent {
        background: #111827;
        color: #F9FAFB;
        border-color: #111827;
      }

      .verdict-card {
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        border: 1px solid;
        margin-bottom: 0.9rem;
      }
      .verdict-spam {
        background: linear-gradient(135deg, #FEF2F2 0%, #FFFFFF 100%);
        border-color: #FECACA;
      }
      .verdict-safe {
        background: linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 100%);
        border-color: #A7F3D0;
      }
      .verdict-label {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
      }
      .verdict-spam .verdict-label { color: #B91C1C; }
      .verdict-safe .verdict-label { color: #047857; }
      .verdict-headline {
        font-size: 1.35rem;
        font-weight: 700;
        color: #111827;
        margin: 0.15rem 0 0 0;
      }

      .signal-tag {
        display: inline-block;
        font-size: 0.78rem;
        padding: 0.22rem 0.6rem;
        margin: 0.18rem;
        border-radius: 8px;
        background: #F3F4F6;
        border: 1px solid #E5E7EB;
        color: #111827;
      }

      div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid rgba(17, 24, 39, 0.09);
        border-radius: 14px;
        padding: 0.85rem 1rem;
      }

      .stButton > button[kind="primary"] {
        background: #111827;
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.25rem;
        font-weight: 600;
      }
      .stButton > button[kind="primary"]:hover {
        background: #1F2937;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLES = {
    "Legitimate Message": "Hey, are we still meeting at the library at 2 PM to review the slides?",
    "Promotional Offer": "Flash sale: 30% off annual workspace plans this weekend only.",
    "Phishing Example": "URGENT: Account suspended. Verify your PIN now at bit.ly/claim-now",
}

RISK_PATTERNS = [
    (r"\b(urgent|act now|immediately|final notice)\b", "Urgency language"),
    (r"\b(free|bonus|winner|claim|prize|voucher)\b", "Reward lure"),
    (r"\b(pin|otp|password|verify|account suspended)\b", "Credential request"),
    (r"(https?://|bit\.ly|tinyurl|t\.co/)", "External link"),
    (r"[₦$€£]\s?\d+|\b\d{3,}\s?(k|m)\b", "Monetary amount"),
]

if "draft_message" not in st.session_state:
    st.session_state.draft_message = ""
if "history" not in st.session_state:
    st.session_state.history = []


@st.cache_resource(show_spinner=False)
def load_classifier():
    return pipeline("text-classification", model=MODEL_ID)


def detect_risk_cues(text: str) -> list[str]:
    cues = [
        label
        for pattern, label in RISK_PATTERNS
        if re.search(pattern, text, flags=re.IGNORECASE)
    ]
    if sum(1 for ch in text if ch.isupper()) > max(12, len(text) * 0.35):
        cues.append("Heavy uppercase")
    return cues


def interpret_prediction(pred: dict) -> tuple[bool, str, float]:
    raw_label = str(pred.get("label", "")).upper()
    is_spam = raw_label in {"LABEL_1", "SPAM"} or "SPAM" in raw_label
    score = min(max(float(pred.get("score", 0.0)), 0.0), 1.0)
    verdict = "SPAM" if is_spam else "NOT SPAM"
    return is_spam, verdict, score


with st.sidebar:
    st.markdown("### Try Sample Messages")
    for label, text in SAMPLES.items():
        if st.button(label, use_container_width=True, key=f"preset_{label}"):
            st.session_state.draft_message = text
            st.rerun()

    st.divider()
    st.markdown("### Privacy & Limits")
    st.caption("Do not paste OTPs, PINs, passwords, or bank details.")
    st.caption(f"Max input: {MAX_INPUT_CHARS} characters. Model scores up to {MAX_MODEL_CHARS} characters.")
    st.caption(f"Model: `{MODEL_ID}`")

    if st.session_state.history:
        st.divider()
        st.markdown("### Session History")
        for item in reversed(st.session_state.history[-MAX_HISTORY:]):
            status = "SPAM" if item["is_spam"] else "SAFE"
            st.caption(f"**{status}** · {item['confidence_pct']}% — {item['preview']}")
        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()

st.markdown(
    """
    <div class="masthead">
      <div class="eyebrow">Ahuvbethel · Public Tool</div>
      <h1 class="hero-title">Spam Guard</h1>
      <p class="hero-copy">
        Check SMS, DMs, or short messages for spam and phishing signals using a pretrained
        transformer model and surface-level risk indicators.
      </p>
      <div class="chip-row">
        <span class="chip accent">Public Demo</span>
        <span class="chip">SMS & Short Text</span>
        <span class="chip">Risk Cues & JSON Export</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    message = st.text_area(
        "Message to check",
        key="draft_message",
        height=150,
        max_chars=MAX_INPUT_CHARS,
        placeholder="Paste a message or select a sample on the left...",
    )
    col_action, col_clear, col_meta = st.columns([1.2, 0.8, 3])
    with col_action:
        run_check = st.button("Check Message", type="primary", use_container_width=True)
    with col_clear:
        if st.button("Reset", use_container_width=True):
            st.session_state.draft_message = ""
            st.rerun()
    with col_meta:
        st.caption(f"{len(message)}/{MAX_INPUT_CHARS} chars · {len(message.split())} words")

if run_check:
    cleaned = message.strip()
    if not cleaned:
        st.warning("Enter a message or choose a sample first.")
    else:
        try:
            classifier = load_classifier()
            with st.spinner("Analyzing message..."):
                pred = classifier(cleaned[:MAX_MODEL_CHARS])[0]

            is_spam, verdict, score = interpret_prediction(pred)
            confidence_pct = round(score * 100, 1)
            cues = detect_risk_cues(cleaned)
            timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

            preview = re.sub(r"\s+", " ", cleaned)[:44]
            st.session_state.history.append(
                {
                    "is_spam": is_spam,
                    "confidence_pct": confidence_pct,
                    "preview": preview,
                }
            )
            st.session_state.history = st.session_state.history[-MAX_HISTORY:]

            card_class = "verdict-spam" if is_spam else "verdict-safe"
            eyebrow_text = "Elevated Risk" if is_spam else "Low Risk"
            headline_text = "Likely Spam / Phishing" if is_spam else "Likely Legitimate"

            st.markdown(
                f"""
                <div class="verdict-card {card_class}">
                  <div class="verdict-label">{eyebrow_text}</div>
                  <div class="verdict-headline">{headline_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Verdict", verdict)
            m2.metric("Confidence", f"{confidence_pct}%")
            m3.metric("Risk Cues", len(cues))
            m4.metric("Scored Length", f"{min(len(cleaned), MAX_MODEL_CHARS)} chars")

            st.progress(score)

            if len(cleaned) > MAX_MODEL_CHARS:
                st.info(
                    f"Only the first {MAX_MODEL_CHARS} characters were passed to the classifier; "
                    "heuristic cues checked the full message."
                )

            left, right = st.columns([1.2, 1])
            with left:
                with st.container(border=True):
                    st.markdown("**Detected Risk Cues**")
                    if cues:
                        tags = "".join(f'<span class="signal-tag">{cue}</span>' for cue in cues)
                        st.markdown(tags, unsafe_allow_html=True)
                    else:
                        st.caption("No common urgency, link, or credential cues found.")

            with right:
                with st.container(border=True):
                    st.markdown("**Audit Report**")
                    report = {
                        "checked_at_utc": timestamp,
                        "verdict": verdict,
                        "confidence_pct": confidence_pct,
                        "risk_cues": cues,
                        "model": MODEL_ID,
                    }
                    payload = json.dumps(report, indent=2)
                    st.code(payload, language="json")
                    st.download_button(
                        "Download JSON Report",
                        data=payload,
                        file_name="spam-guard-report.json",
                        mime="application/json",
                        use_container_width=True,
                    )

        except Exception:
            st.error(
                "The classifier could not finish right now. Please wait a moment and try again, "
                "or reboot the app if the model is still warming up."
            )

st.caption("Disclaimer: Automated predictions can make mistakes; always verify senders independently.")
