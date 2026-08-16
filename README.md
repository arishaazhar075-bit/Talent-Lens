# 🔎 Talent Lens — Interview Response Analyzer

Talent Lens is an NLP-powered tool that analyzes candidate interview responses, scoring semantic alignment with expected answers and identifying skill matches — helping streamline the interview evaluation process.

## ✨ Features

- **Semantic Response Scoring** — Uses pre-trained Sentence-Transformer embeddings (`all-MiniLM-L6-v2`) and cosine similarity to measure how closely a candidate's answer aligns with the expected response.
- **Skill Extraction & Matching** — A dedicated skill-extraction module (`extractor.py`) identifies required vs. matched skills from candidate responses.
- **Transcript Parsing** — Supports PDF transcript parsing via `PyPDF2`.
- **Audio-to-Text Support** — Converts spoken responses to text using `SpeechRecognition`.
- **Candidate Reports** — Generates structured, pandas-based candidate evaluation reports from CSV training data.
- **Interactive UI** — Built with Streamlit for an easy-to-use, browser-based interface.

## 🛠️ Tech Stack

- **Language:** Python
- **NLP:** Sentence-Transformers (`all-MiniLM-L6-v2`), cosine similarity
- **Data Processing:** pandas, PyPDF2, SpeechRecognition
- **Storage:** JSON (candidate/application data)
- **Frontend/Deployment:** Streamlit

## 📁 Project Structure

```
├── analyzer/
│   ├── extractor.py     # Skill extraction & matching
│   └── scorer.py        # Semantic similarity scoring
├── data/
│   ├── sample_data.py
│   ├── skills_list.py
│   └── training_data.csv
├── utils/
│   ├── audio_recorder.py
│   ├── storage.py
│   └── transcript_reader.py
├── app.py                # Streamlit app entry point
└── requirements.txt
```

## 🚀 Getting Started

1. Clone the repository
   ```
   git clone https://github.com/arishaazhar075-bit/Talent-Lens.git
   cd Talent-Lens
   ```

2. Install dependencies
   ```
   pip install -r requirements.txt
   ```

3. Run the app
   ```
   streamlit run app.py
   ```

## 👩‍💻 Author

**Arisha Azhar**
[LinkedIn](https://www.linkedin.com/in/arisha-azhar-160253351) · arishaazhar075@gmail.com
