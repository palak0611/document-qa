import streamlit as st

from rag.chunker import split_into_chunks
from rag.pdf_reader import read_pdf
from rag.vector_store import build_index, load_model, search

@st.cache_resource
def get_model():
    return load_model()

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
    key = tuple(file.file_id for file in files)

    if st.session_state.get("index_key") != key:
        with st.spinner("Creating embeddings..."):
            st.session_state.collection = build_index(get_model(), all_chunks)
        st.session_state.index_key = key

    st.success(f"Stored {st.session_state.collection.count()} chunks")
if "collection" in st.session_state and all_chunks:
    question = st.text_input("Ask a question about your documents")

    if question:
        matches = search(get_model(), st.session_state.collection, question)
        st.subheader("Most relevant passages")
        for m in matches:
            st.markdown(f"**{m['file']}, page {m['page']}** (similarity {m['score']})")
            st.write(m["text"])
            st.divider()