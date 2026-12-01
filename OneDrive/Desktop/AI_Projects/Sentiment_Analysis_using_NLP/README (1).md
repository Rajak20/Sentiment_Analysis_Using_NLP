# Sentiment Analysis with NLP

A Streamlit application that uses a trained Logistic Regression model and TF-IDF vectorizer to classify text into:

- **Good** (positive)
- **Bad** (negative)
- **Neutral**

## Project files

Keep these files together in one folder:

```text
sentiment-analysis/
├── streamlit_app.py
├── model_lr_improved.pkl
├── vectorizer_improved.pkl
└── requirements.txt
```

## Setup

Use Python 3.10–3.12 if possible. The pickle files were saved with scikit-learn 1.6.1, so the requirements pin that version to reduce model-loading compatibility issues.

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**macOS/Linux**
```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run streamlit_app.py
```

## Important: verify label mapping

The app currently maps model classes as `0 = Neutral`, `1 = Good`, and `2 = Bad`, based on sample predictions from the supplied model. If you used a `LabelEncoder` or custom label mapping during training, verify this mapping against your original training code and change `LABEL_MAP` in `streamlit_app.py` if necessary.

## Model details

- Classifier: Logistic Regression
- Text vectorization: TF-IDF
- TF-IDF n-gram range: unigrams and bigrams
- Maximum TF-IDF features: 100,000
