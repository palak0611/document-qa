import streamlit as st

from rag.chunker import split_into_chunks
from rag.pdf_reader import read_pdf

st.title("AI Document Question-Answering")

files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)

all_chunks = []

for file in files:
    pages = read_pdf(file.getvalue(), file.name)

    if not pages:
        st.warning(f"No text found in {file.name}. It may be a scanned PDF.")
        continue

    chunks = split_into_chunks(pages)
    all_chunks.extend(chunks)
    st.success(f"{file.name}: {len(pages)} pages, {len(chunks)} chunks")

if all_chunks:
    with st.expander("Preview first chunk"):
        st.write(all_chunks[0]["text"])