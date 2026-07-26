# 📰 Fake News Detection using Fine-Tuned BERT

<p align="center">
  <img src="banner.png" alt="Project Banner" width="100%">
</p>

An end-to-end Natural Language Processing (NLP) project that fine-tunes a pre-trained **BERT (Bidirectional Encoder Representations from Transformers)** model to classify news articles as **Real** or **Fake**.

Built using **PyTorch**, **Hugging Face Transformers**, and **Streamlit**, the model achieves **98% test accuracy** on a dataset of more than **40,000 news articles**. The repository also includes a pre-trained model and a simple web application for real-time predictions.

---

## 📌 Overview

Fake news has become a major challenge in the digital age, making automated misinformation detection an important NLP task. This project leverages transfer learning with the **BERT (`bert-base-uncased`)** model to build a highly accurate binary text classifier.

The repository includes everything needed to:

- Fine-tune a pre-trained BERT model
- Evaluate model performance
- Save and reload the trained model
- Predict whether a news article is **Real** or **Fake** using a Streamlit web application

---

## 🖥️ Application Preview

The project includes an interactive Streamlit application that allows users to enter any news article and instantly receive a prediction.

<p align="center">
  <img src="images/app_image.png" alt="Fake News Detection App" width="900">
</p>

---

## 🚀 Features

- 🤖 Fine-tuned **BERT (`bert-base-uncased`)** for binary text classification
- ⚡ GPU-accelerated training using **PyTorch** and **CUDA**
- 📊 Achieves **98% test accuracy**
- 📈 Detailed evaluation using Accuracy, Precision, Recall, and F1-score
- 💾 Includes a pre-trained model for immediate inference
- 🌐 Interactive Streamlit web application for real-time predictions
- 🔄 Complete NLP workflow from preprocessing to deployment

---

## 📂 Dataset

This project uses the **GonzaloA/fake_news** dataset available on Hugging Face.

**Dataset Statistics**

| Split | Samples |
|-------|---------:|
| Training | 24,353 |
| Validation | 8,117 |
| Test | 8,117 |
| **Total** | **40,587** |

### Labels

| Label | Meaning |
|------:|---------|
| 0 | Fake |
| 1 | Real |

**Dataset:** https://huggingface.co/datasets/GonzaloA/fake_news

---

## 🏗️ Model

### Base Model

- **Model:** `bert-base-uncased`
- **Architecture:** BERT Sequence Classification
- **Framework:** PyTorch
- **Transformers Library:** Hugging Face Transformers
- **Tokenizer:** BERT Tokenizer

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 2 × 10⁻⁵ |
| Batch Size | 16 |
| Epochs | 1 |
| Hardware | NVIDIA T4 GPU (Google Colab) |

---

## 📈 Results

### Test Performance

| Metric | Score |
|---------|------:|
| Accuracy | **98%** |
| Precision | **0.98** |
| Recall | **0.98** |
| F1-Score | **0.98** |

### Classification Report

```text
              precision    recall  f1-score   support

Fake (0)         0.97       1.00      0.98      3782
Real (1)         1.00       0.97      0.98      4335

accuracy                              0.98      8117
macro avg        0.98       0.98      0.98      8117
weighted avg     0.98       0.98      0.98      8117
```

---

## 🛠️ Tech Stack

| Category | Technologies |
|-----------|--------------|
| Language | Python 3.12 |
| Deep Learning | PyTorch |
| NLP | Hugging Face Transformers |
| Web Framework | Streamlit |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn |
| Hardware | NVIDIA T4 GPU (CUDA) |

---

## 📁 Project Structure

```text
.
├── images/
│   └── app_image.png
├── saved_bert_fake_news_model/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── .gitignore
├── app.py
├── BERT_Fake_News_Detection.ipynb
├── README.md
└── requirements.txt
```

---

## 📦 Pre-trained Model

The repository includes a fine-tuned BERT model stored in the `saved_bert_fake_news_model/` directory. Because the fine-tuned BERT model weights (`saved_bert_fake_news_model/`) exceed GitHub's standard file size limits, they are hosted separately via GitHub Releases.

This allows you to run the Streamlit application immediately without retraining the model.

To train the model from scratch, simply open and execute:

```text
BERT_Fake_News_Detection.ipynb
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/sanaurrehmanarain/fake-news-detection-bert.git

cd fake-news-detection-bert
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model (Optional)

The repository already includes a trained BERT model.

If you wish to retrain it, open the notebook below in **Jupyter Notebook** or **Google Colab** and run all cells.

```text
BERT_Fake_News_Detection.ipynb
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

After launching, open the local URL displayed in the terminal (typically **http://localhost:8501**) to access the web application.

---

## 🔮 Future Improvements

- 🚀 Deploy the application on Streamlit Community Cloud
- 🐳 Containerize the application using Docker
- ⚡ Compare BERT with DistilBERT and ALBERT for faster inference
- 🎯 Improve performance through hyperparameter tuning
- 📊 Add explainability using SHAP or LIME
- 🌐 Build a REST API using FastAPI
- ☁️ Deploy the model on Hugging Face Spaces

---

## 🙏 Acknowledgements

This project makes use of the following open-source tools and resources:

- 🤗 Hugging Face Transformers
- 🤗 Hugging Face Datasets
- PyTorch
- Streamlit
- Scikit-learn
- Google Colab (NVIDIA T4 GPU)
- GonzaloA Fake News Dataset

---

## Citation

If you use this project in academic research, publications, educational
materials, or derivative works, please cite the project.

This repository includes a `CITATION.cff` file, so GitHub provides a
**"Cite this repository"** button in the repository sidebar. You can use it
to obtain citations in BibTeX, APA, and other supported formats.

**Suggested citation:**

Arain, S. U. R. (2026). fake-news-detection-bert (Version 1.0) [Software].
<https://github.com/sanaurrehmanarain/fake-news-detection-bert>

**Author:** Sana Ur Rehman Arain

**Profession:** Data Scientist

**GitHub:** <https://github.com/sanaurrehmanarain>

**Contact:** <sana.arain.work@gmail.com>

If you build upon this work, attribution is appreciated and helps others
discover the original project.

> **Note:** The MIT License requires that the original copyright
> notice be retained in copies of the Software.

---

## 📜 License

This project is licensed under the MIT License. See the
[LICENSE](LICENSE) file for details.
---

## ⭐ Support

If you found this project useful, consider giving the repository a **⭐ Star** on GitHub. It helps others discover the project and motivates future improvements.
