import re
from collections import Counter
from io import BytesIO

import fitz
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


LIMITATION_PATTERNS = [
    r"limitations? of (this|the) (study|work|research|approach)",
    r"limited to",
    r"does not (consider|address|include|support)",
    r"future work",
    r"further research",
    r"remains a challenge",
    r"lack of",
    r"not (explored|investigated|evaluated|considered)",
    r"we leave .* for future",
    r"cannot (handle|capture|address)"
]

FUTURE_PATTERNS = [
    r"future work",
    r"future research",
    r"further investigation",
    r"future studies",
    r"we plan to",
    r"will be explored",
    r"should be investigated",
    r"could be extended"
]


def extract_pdf_text(uploaded_file):
    """Extract text from an uploaded PDF using PyMuPDF."""
    data = uploaded_file.getvalue()
    doc = fitz.open(stream=data, filetype="pdf")
    pages = [page.get_text("text") for page in doc]
    doc.close()
    text = "\n".join(pages)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_sentences(text):
    text = re.sub(r"\s+", " ", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [p.strip(" •-\t") for p in parts if len(p.strip()) > 35]


def matching_sentences(sentences, patterns, limit=8):
    found = []
    for sentence in sentences:
        low = sentence.lower()
        if any(re.search(pattern, low) for pattern in patterns):
            if sentence not in found:
                found.append(sentence)
        if len(found) >= limit:
            break
    return found


def extract_keywords(text, count=12):
    if not text.strip():
        return []
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=80,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b"
        )
        matrix = vectorizer.fit_transform([text])
        scores = matrix.toarray()[0]
        terms = vectorizer.get_feature_names_out()
        ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
        return [term for term, score in ranked[:count] if score > 0]
    except ValueError:
        return []


def make_summary(text, max_sentences=5):
    sentences = clean_sentences(text)
    if not sentences:
        return "The PDF did not contain extractable text. It may be a scanned document; run OCR before analysis."

    # Lightweight extractive summary: rank sentences by TF-IDF sentence importance.
    try:
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform(sentences)
        importance = np.asarray(matrix.sum(axis=1)).ravel()
        chosen = sorted(np.argsort(importance)[-max_sentences:])
        return " ".join(sentences[i] for i in chosen)
    except ValueError:
        return " ".join(sentences[:max_sentences])


def analyze_papers(uploaded_files):
    results = []
    documents = []

    for uploaded in uploaded_files:
        text = extract_pdf_text(uploaded)
        sentences = clean_sentences(text)
        limitations = matching_sentences(sentences, LIMITATION_PATTERNS)
        future_work = matching_sentences(sentences, FUTURE_PATTERNS)

        result = {
            "filename": uploaded.name,
            "text": text,
            "word_count": len(text.split()),
            "keywords": extract_keywords(text),
            "summary": make_summary(text),
            "limitations": limitations,
            "future_work": future_work
        }
        results.append(result)
        documents.append(text if text.strip() else uploaded.name)

    similarity = None
    if len(documents) > 1:
        try:
            matrix = TfidfVectorizer(stop_words="english", max_features=3000).fit_transform(documents)
            similarity = cosine_similarity(matrix)
        except ValueError:
            similarity = None

    gaps = identify_candidate_gaps(results)
    return results, gaps, similarity


def identify_candidate_gaps(results):
    """Create transparent, evidence-linked gap candidates from extracted limitations."""
    evidence_items = []
    for paper in results:
        for sentence in paper["limitations"]:
            evidence_items.append((paper["filename"], sentence))
        for sentence in paper["future_work"]:
            evidence_items.append((paper["filename"], sentence))

    if not evidence_items:
        return []

    # Group evidence by recurring meaningful terms. This is a heuristic, not proof of novelty.
    evidence_texts = [sentence for _, sentence in evidence_items]
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=100,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b"
        )
        matrix = vectorizer.fit_transform(evidence_texts)
        terms = vectorizer.get_feature_names_out()
        scores = np.asarray(matrix.sum(axis=0)).ravel()
        ranked_terms = [terms[i] for i in np.argsort(scores)[::-1]]
    except ValueError:
        ranked_terms = []

    gaps = []
    seen = set()
    for term in ranked_terms:
        normalized = term.lower()
        if normalized in seen or len(normalized) < 4:
            continue
        related = [
            (name, sentence) for name, sentence in evidence_items
            if normalized in sentence.lower()
        ]
        if not related:
            continue
        seen.add(normalized)
        paper_names = sorted(set(name for name, _ in related))
        evidence = " ".join(sentence for _, sentence in related[:2])
        title = f"Further investigation of {term}"
        reason = (
            f"The term '{term}' appears in limitation or future-work statements "
            f"from {len(paper_names)} paper(s). This may indicate an area needing "
            f"additional study; confirm by reviewing related work."
        )
        suggestion = (
            f"Design and evaluate an approach that addresses '{term}', compare it "
            f"with relevant baselines, and test it on additional datasets or settings."
        )
        gaps.append({
            "title": title,
            "reason": reason,
            "evidence": evidence,
            "suggestion": suggestion,
            "papers": paper_names
        })
        if len(gaps) >= 8:
            break
    return gaps


def build_report(results, gaps):
    lines = [
        "RESEARCH RADAR – GAP FINDING SYSTEM",
        "=" * 48,
        "",
        "NOTE: Automatically detected gaps are candidates, not verified claims of novelty.",
        "A researcher must validate them through a broader literature review.",
        ""
    ]
    for index, paper in enumerate(results, 1):
        lines += [
            f"{index}. PAPER: {paper['filename']}",
            f"Word count: {paper['word_count']}",
            "Keywords: " + ", ".join(paper["keywords"]),
            "",
            "SUMMARY:",
            paper["summary"],
            "",
            "LIMITATIONS:"
        ]
        lines += ["- " + x for x in paper["limitations"]] or ["- No explicit limitation detected."]
        lines += ["", "FUTURE WORK:"]
        lines += ["- " + x for x in paper["future_work"]] or ["- No explicit future-work statement detected."]
        lines += ["", "-" * 48, ""]

    lines += ["CANDIDATE RESEARCH GAPS", "=" * 48]
    for i, gap in enumerate(gaps, 1):
        lines += [
            f"{i}. {gap['title']}",
            gap["reason"],
            "Evidence: " + gap["evidence"],
            "Suggested direction: " + gap["suggestion"],
            ""
        ]
    return "\n".join(lines)
