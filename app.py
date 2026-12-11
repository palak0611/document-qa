import streamlit as st

from rag.pdf_reader import read_pdf

st.title("AI Document Question-Answering")

files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)

for file in files:
    pages = read_pdf(file.getvalue(), file.name)

    if not pages:
        st.warning(f"No text found in {file.name}. It may be a scanned PDF.")
        continue

    st.success(f"{file.name}: found text on {len(pages)} pages")
    with st.expander(f"Preview: {file.name}"):
        st.text(pages[0]["text"][:1000])