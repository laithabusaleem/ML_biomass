from __future__ import annotations

import io
from pathlib import Path

import streamlit as st

from argumentator.parsing import extract_text_robust, segment_text_into_sections, summarize_sections
from argumentator.agents import build_persona, STYLE_PRESETS
from argumentator.debate import run_debate


st.set_page_config(page_title="PDF Argumentator", layout="wide")
st.title("PDF Argumentator")
st.caption("Upload two PDFs and generate a simulated debate between them.")

with st.sidebar:
    st.header("Settings")
    style = st.selectbox("Argument Style", list(STYLE_PRESETS.keys()), index=0)
    rounds = st.slider("Rebuttal Rounds", min_value=1, max_value=3, value=2)
    include_summary = st.checkbox("Include Moderator Summary", value=True)
    focus_topic = st.text_input("Focus Topic (optional)")
    enable_ocr = st.checkbox("Enable OCR fallback (for scanned PDFs)", value=True)
    save_extracted = st.checkbox("Save extracted text alongside transcript", value=False)
    st.subheader("AI Provider")
    provider = st.selectbox("Provider", ["stub", "OpenRouter", "OpenAI"], index=0)
    model_name = st.text_input("Model name (optional)", value="")

col1, col2 = st.columns(2)
with col1:
    st.subheader("PDF 1 (Agent Alpha)")
    pdf1 = st.file_uploader("Upload PDF 1", type=["pdf"], key="pdf1")
with col2:
    st.subheader("PDF 2 (Agent Beta)")
    pdf2 = st.file_uploader("Upload PDF 2", type=["pdf"], key="pdf2")

if pdf1 and pdf2:
    # Save to temp and parse
    tmp1 = Path("_tmp_pdf1.pdf")
    tmp2 = Path("_tmp_pdf2.pdf")
    tmp1.write_bytes(pdf1.getvalue())
    tmp2.write_bytes(pdf2.getvalue())

    raw1 = extract_text_robust(tmp1, enable_ocr=enable_ocr)
    raw2 = extract_text_robust(tmp2, enable_ocr=enable_ocr)
    sec1 = segment_text_into_sections(raw1)
    sec2 = segment_text_into_sections(raw2)
    sum1 = summarize_sections(sec1)
    sum2 = summarize_sections(sec2)

    st.subheader("Preview Extracted Text")
    with st.expander("PDF 1 (first sections)"):
        st.text(sum1[:2000])
    with st.expander("PDF 2 (first sections)"):
        st.text(sum2[:2000])

    st.divider()
    if st.button("Start Debate"):
        if focus_topic:
            sum1_topic = f"Topic: {focus_topic}\n" + sum1
            sum2_topic = f"Topic: {focus_topic}\n" + sum2
        else:
            sum1_topic, sum2_topic = sum1, sum2
        alpha = build_persona("Agent Alpha", sum1_topic, style=style)
        beta = build_persona("Agent Beta", sum2_topic, style=style)
        transcript = run_debate(
            alpha,
            beta,
            style=style,
            num_rebuttal_rounds=rounds,
            include_moderator_summary=include_summary,
            provider=provider.lower(),
            model_name=model_name.strip() or None,
        )

        st.subheader("Debate Transcript")
        st.markdown("### Opening Statements")
        st.markdown("**Agent Alpha:**")
        st.write(transcript.opening_alpha)
        st.markdown("**Agent Beta:**")
        st.write(transcript.opening_beta)

        for i, r in enumerate(transcript.rounds, start=1):
            st.markdown(f"### Rebuttal Round {i}")
            st.markdown("**Agent Alpha:**")
            st.write(r.alpha_text)
            st.markdown("**Agent Beta:**")
            st.write(r.beta_text)
            st.caption(f"Argument Strength — Alpha: {r.scores['alpha_strength']:.2f} | Beta: {r.scores['beta_strength']:.2f}")

        if transcript.moderator_summary:
            st.markdown("### Moderator Summary")
            st.write(transcript.moderator_summary)

        # Export
        export_md = io.StringIO()
        export_md.write("# PDF Argumentator Transcript\n\n")
        export_md.write("## Opening Statements\n\n")
        export_md.write("### Agent Alpha\n\n" + transcript.opening_alpha + "\n\n")
        export_md.write("### Agent Beta\n\n" + transcript.opening_beta + "\n\n")
        for i, r in enumerate(transcript.rounds, start=1):
            export_md.write(f"## Rebuttal Round {i}\n\n")
            export_md.write("### Agent Alpha\n\n" + r.alpha_text + "\n\n")
            export_md.write("### Agent Beta\n\n" + r.beta_text + "\n\n")
            export_md.write(f"Strength — Alpha: {r.scores['alpha_strength']:.2f} | Beta: {r.scores['beta_strength']:.2f}\n\n")
        if transcript.moderator_summary:
            export_md.write("## Moderator Summary\n\n" + transcript.moderator_summary + "\n")

        st.download_button(
            label="Export Debate (Markdown)",
            file_name="debate_transcript.md",
            mime="text/markdown",
            data=export_md.getvalue().encode("utf-8"),
        )

        if save_extracted:
            st.download_button(
                label="Download Extracted Text — PDF1",
                file_name="pdf1_extracted.txt",
                mime="text/plain",
                data=sum1.encode("utf-8"),
            )
            st.download_button(
                label="Download Extracted Text — PDF2",
                file_name="pdf2_extracted.txt",
                mime="text/plain",
                data=sum2.encode("utf-8"),
            )


