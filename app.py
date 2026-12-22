import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Spam Classifier", page_icon="📩")
st.title("Spam Message Classifier")
st.write("Paste an SMS or message below to classify it as SPAM or NOT SPAM.")

@st.cache_resource
def load_classifier():
    return pipeline(
        "text-classification",
        model="mrm8488/bert-tiny-finetuned-sms-spam-detection",
    )

classifier = load_classifier()

message = st.text_area("Message text", height=140, placeholder="e.g., Congratulations! You won a free airtime voucher...")

if st.button("Classify Message"):
    if not message.strip():
        st.warning("Enter a message first.")
    else:
        with st.spinner("Analyzing..."):
            prediction = classifier(message[:512])[0]
        raw_label = str(prediction.get("label", "")).upper()
        is_spam = "1" in raw_label or "SPAM" in raw_label
        verdict = "SPAM" if is_spam else "NOT SPAM"
        confidence = round(float(prediction["score"]) * 100, 1)
        st.subheader(f"Result: {verdict}")
        st.caption(f"Confidence: {confidence}% (raw model label: {prediction['label']})")
