# Research Radar – Gap Finding System

A student-friendly B.Tech AIML prototype that analyzes uploaded research-paper PDFs, extracts summaries and limitation/future-work statements, compares papers with TF-IDF cosine similarity, and proposes candidate research directions.

## Features
- Upload multiple PDF research papers
- Extract PDF text
- Generate extractive summaries
- Extract keywords using TF-IDF
- Detect limitation and future-work statements using NLP patterns
- Compare papers using cosine similarity
- Generate evidence-linked candidate research gaps
- Download a text report

## Requirements
- Python 3.10 or newer
- Internet connection for installing packages
- Research papers in text-based PDF format

## Run on Windows

1. Download and extract this project ZIP.
2. Open the extracted folder.
3. Open Command Prompt in this folder.
4. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

5. Activate it:

   ```bash
   venv\Scripts\activate
   ```

6. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

7. Start the application:

   ```bash
   streamlit run app.py
   ```

8. Streamlit will display a local URL, usually `http://localhost:8501`. Open it in your browser.
9. Upload two or more research-paper PDFs and click **Analyze Papers**.

## Run on macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## GitHub upload

1. Create a new GitHub repository named `research-radar-gap-finding-system`.
2. Extract this ZIP.
3. Upload `app.py`, `analyzer.py`, `requirements.txt`, `README.md`, and `.gitignore` to the repository.
4. Commit the files.

Or use Git:

```bash
git init
git add .
git commit -m "Initial Research Radar project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/research-radar-gap-finding-system.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## Project workflow

PDF upload → Text extraction → NLP preprocessing → Keyword extraction and summarization → Limitation/future-work detection → TF-IDF paper comparison → Candidate gap generation → Report download.

## Important research limitation

This is a transparent prototype. It detects statements and recurring themes in the papers supplied by the user. It cannot guarantee that a suggested gap is genuinely novel or absent from all published research. Verify candidate gaps through scholarly databases and expert review.

Scanned/image-only PDFs may need OCR before their text can be extracted.
