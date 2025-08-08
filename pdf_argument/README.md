## PDF Argumentator

An app that lets users upload two PDFs and generates a simulated, structured argument between them. Each PDF becomes an AI agent with its own persona inferred from the document's tone and claims.

### Features
- Upload two PDFs and extract text (PyMuPDF)
- Segment into sections; summarize for persona inference
- Persona styles: Academic, Casual, Political, Sarcastic
- Debate flow: opening statements, 1–3 rebuttal rounds, optional moderator summary
- Heuristic argument strength scoring per round
- Export transcript as Markdown
- Robust PDF parsing: PyMuPDF → pdfplumber → OCR fallback (Tesseract)
- AI providers: local stub (default), OpenRouter, OpenAI

### Stack
- Frontend: Streamlit
- Backend: Python modules (`argumentator/*`)
- PDF parsing: PyMuPDF
- Optional LLM integration: replace stub in `argumentator/debate.py` with API calls

### Run locally

```bash
pip install -r requirements.txt
streamlit run pdf_argument/app.py
```

Open the UI, upload two PDFs, select style and rounds, and click "Start Debate".

### AI generation
- Default provider is a deterministic local stub (no API).
- To use OpenRouter: set `OPENROUTER_API_KEY` in your environment and pick provider "OpenRouter" in the sidebar.
- To use OpenAI: set `OPENAI_API_KEY` and select provider "OpenAI".

### OCR (for scanned PDFs)
- Install Tesseract on Windows: see `https://github.com/UB-Mannheim/tesseract/wiki`.
- Ensure the Tesseract executable is on PATH or configure `pytesseract.pytesseract.tesseract_cmd`.

### Project structure
```
pdf_argument/
  app.py                  # Streamlit UI
  argumentator/
    __init__.py
    parsing.py            # PDF extract + segmentation + summary
    agents.py             # Persona inference, style presets
    debate.py             # Debate orchestration and transcript
    prompts.py            # Prompt templates
    scoring.py            # Heuristic scoring
    factcheck.py          # Simple cross-ref between PDFs (optional)
```

### Notes
- The current debate generation is a deterministic prompt stub. To use a real LLM, call your provider inside `argumentator/debate.py`'s `_simulate_with_prompt`.
- The segmentation and persona inference are heuristic; adjust as needed.

### License
MIT


