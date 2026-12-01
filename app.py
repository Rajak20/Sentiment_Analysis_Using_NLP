import pickle
from pathlib import Path

import streamlit as st

# Keep these files in the same folder as this Streamlit app.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_lr_improved.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer_improved.pkl"

# Mapping inferred from the model's sample predictions:
# 0 = Neutral, 1 = Good/Positive, 2 = Bad/Negative.
# If your original training LabelEncoder used a different order, update this mapping.
LABEL_MAP = {
    0: "Neutral",
    1: "Good",
    2: "Bad",
}

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered",
)

@st.cache_resource
def load_artifacts():
    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)
    with VECTORIZER_PATH.open("rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer

st.title("💬 Sentiment Analysis")
st.write("Enter a sentence or review to classify its sentiment as **Good**, **Bad**, or **Neutral**.")

try:
    model, vectorizer = load_artifacts()
except FileNotFoundError as error:
    st.error(
        f"Could not find `{error.filename}`. Place both "
        "`model_lr_improved.pkl` and `vectorizer_improved.pkl` in the same "
        "folder as `streamlit_app.py`."
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to load the model files: {error}")
    st.stop()

review = st.text_area(
    "Enter your text",
    placeholder="Example: The service was excellent and the staff were very helpful.",
    height=150,
)

if st.button("Analyze Sentiment", type="primary", use_container_width=True):
    cleaned_text = review.strip()

    if not cleaned_text:
        st.warning("Please enter some text before analyzing.")
    else:
        try:
            features = vectorizer.transform([cleaned_text])
            prediction = int(model.predict(features)[0])
            sentiment = LABEL_MAP.get(prediction, f"Unknown class ({prediction})")

            result_styles = {
                "Good": ("🟢", "success"),
                "Bad": ("🔴", "error"),
                "Neutral": ("🟡", "info"),
            }
            emoji, style = result_styles.get(sentiment, ("ℹ️", "warning"))

            st.subheader("Prediction")
            if style == "success":
                st.success(f"{emoji} {sentiment} sentiment")
            elif style == "error":
                st.error(f"{emoji} {sentiment} sentiment")
            elif style == "info":
                st.info(f"{emoji} {sentiment} sentiment")
            else:
                st.warning(f"{emoji} {sentiment}")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(features)[0]
                st.subheader("Class probabilities")
                probability_by_label = {
                    LABEL_MAP.get(int(class_id), f"Class {class_id}"): float(probability)
                    for class_id, probability in zip(model.classes_, probabilities)
                }
                for label in ("Good", "Bad", "Neutral"):
                    if label in probability_by_label:
                        value = probability_by_label[label]
                        st.write(f"**{label}:** {value:.1%}")
                        st.progress(value)

        except Exception as error:
            st.error(f"Prediction failed: {error}")

st.divider()
st.caption(
    "Model: Logistic Regression | Text features: TF-IDF. "
    "Predictions depend on the patterns learned from the training data."
)
