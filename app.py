import json
import re
import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="Spam Classifier · Ahuvbethel",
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
          radial-gradient(circle at 12% 8%, rgba(30, 58, 138, 0.08), transparent 42%),
          radial-gradient(circle at 88% 14%, rgba(15, 118, 110, 0.07), transparent 38%),
          #F6F5F1;
      }

      .block-container {
        max-width: 1080px;
        padding-top: 2.25rem;
        padding-bottom: 3.5rem;
      }

      [data-testid="stSidebar"] {
        background: #FAF9F6;
        border-right: 1px solid rgba(17, 24, 39, 0.08);
      }

      .masthead {
        background: rgba(255, 255, 255, 0.82);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(17, 24, 39, 0.09);
        border-radius: 22px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 12px 32px -24px rgba(15, 23, 42, 0.25);
      }

      .eyebrow {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: #52525B;
        margin-bottom: 0.45rem;
      }

      .hero-title {
        font-family: 'Instrument Serif', Georgia, serif;
        font-size: clamp(2.1rem, 4vw, 3rem);
        font-weight: 400;
        line-height: 1.05;
        color: #111827;
        margin: 0 0 0.5rem 0;
      }

      .hero-copy {
        color: #4B5563;
        font-size: 0.98rem;
        max-width: 62ch;
        margin: 0 0 0.9rem 0;
      }

      .chip-row { display: flex; flex-wrap: wrap; gap: 0.45rem; }
      .chip {
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.28rem 0.7rem;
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
        border-radius: 18px;
        padding: 1.35rem 1.5rem;
        border: 1px solid;
        margin-bottom: 1rem;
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
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
      }
      .verdict-spam .verdict-label { color: #B91C1C; }
      .verdict-safe .verdict-label { color: #047857; }
      .verdict-headline {
        font-size: 1.45rem;
        font-weight: 700;
        color: #111827;
        margin: 0.2rem 0 0.25rem 0;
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
        border-radius: 16px;
        padding: 0.9rem 1.05rem;
      }

      .stButton > button[kind="primary"] {
        background: #111827;
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.35rem;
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
    "Study Check-in": "Hey, are we still meeting at the library at 2 PM to review the slides?",
    "Brand Promo": "Flash sale: 30% off annual workspace plans this weekend only.",
    "Credential Phish": "URGENT: Account suspended. Verify your PIN now at bit.ly/claim-now",
}

SPAM_PATTERNS = [
    (r"\b(urgent|act now|immediately|final notice)\b", "Urgency cue"),
    (r"\b(free|bonus|winner|claim|prize|voucher)\b", "Reward lure"),
    (r"\b(pin|otp|password|verify|account suspended)\b", "Credential request"),
    (r"(https?://|bit\.ly|tinyurl|t\.co/)", "External link"),
    (r"[₦$€£]\s?\d+|\b\d{3,}\s?(k|m)\b", "Monetary figure"),
]

if "draft_message" not in st.session_state:
    st.session_state.draft_message = ""
if "history" not in st.session_state:
    st.session_state.history = []

@st.cache_resource
def load_classifier():
    return pipeline(
        "text-classification",
        model="mrm8488/bert-tiny-finetuned-sms-spam-detection",
    )

def detect_heuristics(text: str) -> list[str]:
    hits = [label for pat, label in SPAM_PATTERNS if re.search(pat, text, flags=re.IGNORECASE)]
    if sum(1 for c in text if c.isupper()) > max(12, len(text) * 0.35):
        hits.append("Heavy caps")
    return hits

with st.sidebar:
    st.markdown("### Presets")
    for label, text in SAMPLES.items():
        if st.button(label, use_container_width=True, key=f"sample_{label}"):
            st.session_state.draft_message = text
            st.rerun()

    st.divider()
    st.markdown("### Model Spec")
    st.caption("`mrm8488/bert-tiny-finetuned-sms-spam-detection`")
    st.caption("Optimized for SMS & short messages (≤512 chars).")

    if st.session_state.history:
        st.divider()
        st.markdown("### Recent Checks")
        for item in reversed(st.session_state.history[-5:]):
            badge = "SPAM" if item["is_spam"] else "SAFE"
            st.caption(f"**{badge}** · {item['conf']}% — {item['preview']}")
        if st.button("Clear history", use_container_width=True):
            st.session_state.history = []
            st.rerun()

st.markdown(
    """
    <div class="masthead">
      <div class="eyebrow">Ahuvbethel · AI Practical Suite · 01 / 04</div>
      <h1 class="hero-title">Spam Message Classifier</h1>
      <p class="hero-copy">
        Pretrained transformer screening paired with heuristic risk cues and session audit logs.
      </p>
      <div class="chip-row">
        <span class="chip accent">Live Inference</span>
        <span class="chip">BERT-Tiny SMS</span>
        <span class="chip">Heuristic Signals</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    message = st.text_area(
        "Message payload",
        key="draft_message",
        height=155,
        placeholder="Paste an SMS, DM, or email snippet, or choose a preset on the left...",
    )
    col_btn, col_meta = st.columns([1, 3])
    with col_btn:
        analyze = st.button("Run Classification", type="primary", use_container_width=True)
    with col_meta:
        st.caption(f"{len(message)} characters · {len(message.split())} words")

if analyze:
    if not message.strip():
        st.warning("Enter a message or pick a preset first.")
    else:
        try:
            classifier = load_classifier()
            with st.spinner("Evaluating message semantics..."):
                pred = classifier(message[:512])[0]

            raw_label = str(pred.get("label", "")).upper()
            is_spam = "1" in raw_label or "SPAM" in raw_label
            verdict = "SPAM" if is_spam else "NOT SPAM"
            score = float(pred["score"])
            conf = round(score * 100, 1)
            signals = detect_heuristics(message)

            st.session_state.history.append(
                {
                    "is_spam": is_spam,
                    "conf": conf,
                    "preview": message.strip().replace("\n", " ")[:42],
                }
            )

            card_cls = "verdict-spam" if is_spam else "verdict-safe"
            tag_text = "High-Risk Signal" if is_spam else "Cleared Inbox Check"
            headline = "Flagged as likely spam" if is_spam else "Looks like legitimate copy"
            st.markdown(
                f"""
                <div class="verdict-card {card_cls}">
                  <div class="verdict-label">{tag_text}</div>
                  <div class="verdict-headline">{headline}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Verdict", verdict)
            m2.metric("Confidence", f"{conf}%")
            m3.metric("Risk Cues", len(signals))
            m4.metric("Model Label", pred.get("label", "N/A"))

            st.progress(min(max(score, 0.0), 1.0))

            left, right = st.columns([1.2, 1])
            with left:
                with st.container(border=True):
                    st.markdown("**Surface Cues Detected**")
                    if signals:
                        chips = "".join(f'<span class="signal-tag">{s}</span>' for s in signals)
                        st.markdown(chips, unsafe_allow_html=True)
                    else:
                        st.caption("No obvious phishing, link, or urgency patterns detected.")
            with right:
                with st.container(border=True):
                    st.markdown("**Exportable Audit JSON**")
                    audit = {
                        "verdict": verdict,
                        "confidence_pct": conf,
                        "raw_label": pred.get("label"),
                        "heuristic_cues": signals,
                    }
                    st.code(json.dumps(audit, indent=2), language="json")
        except Exception as exc:
            st.error(f"Inference error: {exc}")
