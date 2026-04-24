# 📝 Text Summarization API (FastAPI + BART)

## 📌 Overview
This project is an NLP-based text summarization system built using the **BART (Bidirectional and Auto-Regressive Transformers)** model from Hugging Face. It provides a REST API using FastAPI to generate high-quality abstractive summaries from long text inputs.

---

## 🚀 Features
- Abstractive text summarization
- High-accuracy model (facebook/bart-large-cnn)
- FastAPI REST API
- Beam search decoding for improved summary quality
- Scalable and modular backend structure

---

## 🧠 Model Used
- **facebook/bart-large-cnn**
- Fine-tuned on the CNN/DailyMail dataset
- Suitable for news articles and long-form text summarization

---

## 🧰 Tech Stack
- Python
- FastAPI
- Hugging Face Transformers
- PyTorch

---

## 📁 Project Structure
```

text-summarizer-fastapi/
│
├── app/
│   ├── main.py
│   ├── model/
│   │   ├── load_model.py
│   │   └── inference.py
│   ├── schemas/
│   │   └── request.py
│
├── notebooks/
│   └── training.ipynb
│
├── saved_model/
│
├── requirements.txt
├── README.md
└── .gitignore

````

---

## ⚙️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/transformer-text-summarization-api.git
cd transformer-text-summarization-api
pip install -r requirements.txt
````

---

## ▶️ Run the API

```bash
uvicorn app.main:app --reload
```

Open in browser:
👉 [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📡 API Endpoint

### POST `/summarize`

#### Request:

```json
{
  "text": "Enter your long text here..."
}
```

#### Response:

```json
{
  "summary": "Generated summary text"
}
```

---

## ⚙️ Model Configuration

```python
MODEL_NAME = "facebook/bart-large-cnn"
```

### Decoding Strategy:

* Beam Search (`num_beams=6`)
* Length Penalty (`length_penalty=2.0`)
* No Repeat N-grams (`no_repeat_ngram_size=3`)
* Min/Max length control

---

## 📊 Performance Evaluation

* Evaluated using **ROUGE metrics (ROUGE-1, ROUGE-2, ROUGE-L)**
* Compared model outputs for coherence and fluency

---

## ⚠️ Notes

* First run may take time to download the model (~1.5GB)
* Requires sufficient RAM for smooth inference

---

## ✨ Future Improvements

* Add JWT authentication
* Deploy on cloud (AWS / Render)
* Add model comparison (T5 vs BART vs Pegasus)
* Implement caching for faster responses

---

## 👨‍💻 Author

Dheeraj Singh


