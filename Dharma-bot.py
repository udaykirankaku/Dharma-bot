import streamlit as st
import pandas as pd
import re
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from gtts import gTTS
from lime.lime_text import LimeTextExplainer
import os

 
# PAGE CONFIG


st.set_page_config(
    page_title="Dharma Bot – Digital Krishna",
    layout="centered"
)

st.title(" Dharma Bot – Digital Krishna")
st.subheader("Emotion AI Guided by the Bhagavad Gita")

st.markdown("""
Dharma Bot understands **human emotions**, explains **why** it understood them,
and responds with **Bhagavad Gita guidance**.

 Harmful or criminal thoughts are blocked for safety.
""")


# LOAD GITA DATA


@st.cache_resource
def load_gita():
    df = pd.read_csv("bgsloka.csv")
    df.columns = df.columns.str.strip().str.lower()
    return df

gita_df = load_gita()


# LOAD EMOTION MODEL


@st.cache_resource
def load_model():
    model_name = "bhadresh-savani/distilbert-base-uncased-emotion"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        return_all_scores=True
    )

classifier = load_model()


# SAFETY LAYER


DANGEROUS = [
    "rape","kill","murder","stab","shoot",
    "assault","molest","bomb","terror","suicide"
]

def safety_check(text):
    t = text.lower()
    for w in DANGEROUS:
        if re.search(rf"\b{w}\b", t):
            return False
    return True


# RULE-BASED EMOTION OVERRIDE (CRITICAL FIX)

def rule_based_override(text):
    t = text.lower()

    fear_patterns = [
        "what if",
        "everything goes wrong",
        "future",
        "fail",
        "failure",
        "afraid",
        "scared",
        "worried",
        "anxious"
    ]

    if any(p in t for p in fear_patterns):
        return "fear", "anxiety"

    return None, None


# EMOTION EXPANSION (27-LEVEL LOGIC)


def expand_emotion(base, text):
    t = text.lower()

    if base == "fear":
        return "anxiety"
    if base == "anger":
        return "anger"
    if base == "sadness":
        return "sadness"
    if base == "joy":
        return "peace"
    if base == "neutral":
        return "calmness"

    return base


# EMOTION DETECTION (FINAL, FIXED)


def detect_emotion(text):
    base_override, final_override = rule_based_override(text)
    if base_override:
        return base_override, final_override

    preds = classifier(text)[0]
    base = max(preds, key=lambda x: x["score"])["label"].lower()

    normalize = {
        "neutral": "calmness",
        "joy": "joy",
        "anger": "anger",
        "fear": "fear",
        "sadness": "sadness",
        "disgust": "disgust",
        "surprise": "surprise",
        "love": "love"
    }

    base_emotion = normalize.get(base, "confusion")
    final_emotion = expand_emotion(base_emotion, text)

    return base_emotion, final_emotion


# GITA EMOTION → SLOKA MAP


EMOTION_SLOKA = {
    "anger": (2, 63),
    "fear": (2, 40),
    "anxiety": (18, 66),
    "sadness": (2, 14),
    "peace": (2, 71),
    "calmness": (2, 71),
    "confusion": (2, 7)
}

def get_sloka(emotion):
    ch, vs = EMOTION_SLOKA.get(emotion, (2, 7))
    return gita_df[(gita_df.chapter == ch) & (gita_df.verse == vs)].iloc[0]


# KRISHNA GUIDANCE (REAL DIFFERENCE)


KRISHNA_GUIDANCE = {
    "anxiety": "Do not fear the future. Perform your duty in the present and surrender the results to Me.",
    "fear": "You are not alone. Fear arises when you forget your true nature.",
    "anger": "Anger clouds wisdom. Pause, breathe, and regain clarity.",
    "confusion": "When the mind is confused, act without attachment.",
    "sadness": "This sorrow is temporary. You are eternal.",
    "calmness": "Remain steady. Do not cling even to peace."
}


# LIME EXPLAINABILITY


explainer = LimeTextExplainer(
    class_names=["anger","fear","joy","sadness","love","surprise","disgust"]
)

def lime_predict(texts):
    outputs = []
    for t in texts:
        preds = classifier(t)[0]
        outputs.append([p["score"] for p in preds])
    return outputs


# UI


user_text = st.text_area(" What is troubling your mind?", height=120)
voice = st.checkbox(" Krishna voice guidance")
explain = st.checkbox(" Explain AI decision (LIME)")

if st.button(" Get Dharma Guidance"):

    if not user_text.strip():
        st.warning("Please enter your thoughts.")
        st.stop()

    if not safety_check(user_text):
        st.error("Harmful or criminal intent detected. This violates law and Dharma.")
        st.stop()

    base_emotion, final_emotion = detect_emotion(user_text)
    sloka = get_sloka(final_emotion)

    st.success(f"**Detected Emotion:** {base_emotion.capitalize()}")
    st.success(f"**Refined Emotion:** {final_emotion.capitalize()}")

    st.markdown(f"###  Bhagavad Gita {sloka.chapter}:{sloka.verse}")
    st.text(sloka.shloka)
    st.markdown(sloka.engmeaning)

    # Sloka Voice
    if voice:
        gTTS(sloka.shloka, lang="hi").save("sloka.mp3")
        st.audio("sloka.mp3")

    # Krishna Guidance Voice (SEPARATE)
    if final_emotion in KRISHNA_GUIDANCE:
        st.markdown("###  Krishna Speaks")
        guidance = KRISHNA_GUIDANCE[final_emotion]
        st.info(guidance)

        if voice:
            gTTS(guidance, lang="en", slow=True).save("krishna_voice.mp3")
            st.audio("krishna_voice.mp3")

    # Explainability
    if explain:
        st.markdown("###  Explainable AI View")
        exp = explainer.explain_instance(
            user_text,
            lime_predict,
            num_features=6
        )
        st.components.v1.html(exp.as_html(), height=350)
