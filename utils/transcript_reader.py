from PyPDF2 import PdfReader


def read_transcript_file(uploaded_file):
    """Takes a Streamlit uploaded file (txt or pdf) and returns its text content."""
    if uploaded_file.name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    else:  # assume .txt
        return uploaded_file.read().decode("utf-8")