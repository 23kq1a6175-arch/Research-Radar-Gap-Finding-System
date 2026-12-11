import streamlit as st
import pandas as pd
import plotly.express as px
from analyzer import analyze_papers, build_report

st.set_page_config(page_title="Research Radar", page_icon="🔎", layout="wide")

st.title("🔎 Research Radar – Gap Finding System")
st.caption("AI-assisted research paper analysis, limitation extraction, and candidate research-gap discovery.")

with st.sidebar:
    st.header("How to use")
    st.write("1. Upload two or more research-paper PDFs.")
    st.write("2. Click **Analyze Papers**.")
    st.write("3. Review summaries, limitations, and candidate gaps.")
    st.write("4. Download the analysis report.")
    st.info("This starter version uses local NLP/ML methods. Treat detected gaps as candidates that require verification against the literature.")

uploads = st.file_uploader(
    "Upload research papers (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

if uploads:
    st.write(f"**{len(uploads)} PDF file(s) selected.**")
    for f in uploads:
        st.write("•", f.name)

if st.button("Analyze Papers", type="primary", disabled=not uploads):
    with st.spinner("Extracting and analyzing your research papers..."):
        try:
            results, gaps, similarity = analyze_papers(uploads)
            st.session_state["rr_results"] = results
            st.session_state["rr_gaps"] = gaps
            st.session_state["rr_similarity"] = similarity
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

if "rr_results" in st.session_state:
    results = st.session_state["rr_results"]
    gaps = st.session_state["rr_gaps"]
    similarity = st.session_state["rr_similarity"]

    st.divider()
    st.subheader("1. Research paper overview")
    overview = pd.DataFrame([{
        "Paper": r["filename"],
        "Word count": r["word_count"],
        "Main keywords": ", ".join(r["keywords"][:5])
    } for r in results])
    st.dataframe(overview, use_container_width=True, hide_index=True)

    st.subheader("2. Paper summaries")
    for i, r in enumerate(results, 1):
        with st.expander(f"{i}. {r['filename']}", expanded=(i == 1)):
            st.markdown("**Summary**")
            st.write(r["summary"])
            st.markdown("**Detected limitations**")
            if r["limitations"]:
                for item in r["limitations"]:
                    st.write("•", item)
            else:
                st.write("No explicit limitation sentence was detected. Review the PDF manually.")
            st.markdown("**Future-work statements**")
            if r["future_work"]:
                for item in r["future_work"]:
                    st.write("•", item)
            else:
                st.write("No explicit future-work statement was detected.")

    st.subheader("3. Candidate research gaps")
    if gaps:
        for i, gap in enumerate(gaps, 1):
            st.markdown(f"**{i}. {gap['title']}**")
            st.write(gap["reason"])
            st.caption("Evidence: " + gap["evidence"])
    else:
        st.info("Not enough limitation/future-work evidence was found to suggest candidate gaps.")

    st.subheader("4. Research paper similarity")
    if similarity is not None and len(results) > 1:
        labels = [r["filename"] for r in results]
        fig = px.imshow(
            similarity,
            x=labels,
            y=labels,
            text_auto=".2f",
            color_continuous_scale="Blues",
            zmin=0,
            zmax=1,
            aspect="auto",
            title="TF-IDF cosine similarity"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Upload at least two papers to compare similarity.")

    st.subheader("5. Suggested research directions")
    for gap in gaps:
        st.write("• Investigate:", gap["title"])
        st.write("  Possible direction:", gap["suggestion"])

    report = build_report(results, gaps)
    st.download_button(
        "⬇️ Download research analysis report",
        data=report,
        file_name="research_radar_analysis.txt",
        mime="text/plain"
    )

st.divider()
st.caption("Research Radar is a decision-support prototype. It does not prove that a gap is novel; verify every candidate using a broader literature review.")
