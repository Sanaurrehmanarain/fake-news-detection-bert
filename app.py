import streamlit as st
import torch
from transformers import AutoTokenizer, BertForSequenceClassification

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# --- 2. Load Model & Tokenizer (Cached for speed) ---
# The @st.cache_resource decorator ensures the model only loads once,
# preventing the app from freezing every time you click "Predict".
@st.cache_resource
def load_model():
    model_path = "./saved_bert_fake_news_model"

    try:
        # AutoTokenizer correctly picks up the fast tokenizer
        # (tokenizer.json / tokenizer_config.json) instead of requiring
        # vocab.txt like BertTokenizer does.
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = BertForSequenceClassification.from_pretrained(model_path)
        # Put the model in evaluation mode
        model.eval()
        return tokenizer, model
    except Exception as e:
        st.error(f"Error loading model. Did you save it to {model_path}? Details: {e}")
        return None, None

tokenizer, model = load_model()

# --- 3. App Header ---
st.title("📰 BERT Fake News Detector")
st.markdown("""
Welcome! This app uses a fine-tuned **BERT** (Bidirectional Encoder Representations from Transformers) Deep Learning model to classify news articles as **Real** or **Fake**. 
Paste a headline and article snippet below to test it out!
""")

st.divider()

# --- 4. User Input Area ---
headline = st.text_input("News Headline:", placeholder="e.g., Aliens Land in Central Park!")
article_text = st.text_area("Article Text Snippet (Optional):", placeholder="Paste the first few sentences of the article here...", height=150)

# --- 5. Prediction Logic ---
if st.button("Predict 🧠", type="primary"):
    if model is None or tokenizer is None:
        st.error("Model failed to load — check the error message above before predicting.")
    elif not headline.strip():
        st.warning("Please enter at least a headline to make a prediction.")
    else:
        with st.spinner('Analyzing text...'):
            # Combine just like we did in training
            combined_text = f"{headline} - {article_text}"

            # Tokenize
            inputs = tokenizer(
                combined_text,
                padding='max_length',
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )

            # Predict
            with torch.no_grad():
                outputs = model(**inputs)
                prediction = torch.argmax(outputs.logits, dim=1).item()

                # Calculate confidence percentage using Softmax
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=1)
                confidence = probabilities.max().item() * 100

            # --- 6. Display Results ---
            st.divider()
            st.subheader("Results")

            if prediction == 1:
                st.success(f"✅ **Prediction: REAL NEWS**")
            else:
                st.error(f"🚨 **Prediction: FAKE NEWS**")

            st.metric(label="Model Confidence", value=f"{confidence:.2f}%")