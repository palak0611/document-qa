import streamlit as st

from rag.chunker import split_into_chunks
from rag.generator import generate_answer
from rag.pdf_reader import read_pdf
from rag.vector_store import build_index, load_model, search

st.set_page_config(page_title="AI Document Q&A", page_icon="📄")

@st.cache_resource
def get_model():
    return load_model()

st.title("📄 AI Document Question-Answering")
st.caption("Upload PDFs, ask questions and see which pages the answers came from.")

with st.sidebar:
    st.header("Settings")
    files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
    top_k = st.slider("Passages to retrieve", 1, 8, 4)
    min_score = st.slider("Minimum similarity", 0.0, 1.0, 0.40, 0.05)

if not files:
    st.info("Upload one or more PDFs in the sidebar to begin.")
    st.stop()

all_chunks = []
for file in files:
    pages = read_pdf(file.getvalue(), file.name)
    if not pages:
        st.sidebar.warning(f"No text found in {file.name}. It may be a scanned PDF.")
        continue
    chunks = split_into_chunks(pages)
    all_chunks.extend(chunks)
    st.sidebar.success(f"{file.name}: {len(pages)} pages, {len(chunks)} chunks")

if not all_chunks:
    st.stop()

key = tuple(file.file_id for file in files)
if st.session_state.get("index_key") != key:
    with st.spinner("Creating embeddings..."):
        st.session_state.collection = build_index(get_model(), all_chunks)
    st.session_state.index_key = key
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        if item["sources"]:
            with st.expander("Sources"):
                for i, m in enumerate(item["sources"], start=1):
                    st.markdown(f"**Source {i}: {m['file']}, page {m['page']}** (similarity {m['score']})")
                    st.write(m["text"])

question = st.chat_input("Ask a question about your documents")

if question:
    with st.chat_message("user"):
        st.write(question)

    matches = search(get_model(), st.session_state.collection, question, top_k)
    relevant = [m for m in matches if m["score"] >= min_score]

    with st.chat_message("assistant"):
        if not relevant:
            answer = "I could not find this in the documents."
            st.write(answer)
        else:
            with st.spinner("Writing answer..."):
                try:
                    answer = generate_answer(question, relevant)
                except Exception as error:
                    answer = f"Could not generate an answer: {error}"
            st.write(answer)
            with st.expander("Sources"):
                for i, m in enumerate(relevant, start=1):
                    st.markdown(f"**Source {i}: {m['file']}, page {m['page']}** (similarity {m['score']})")
                    st.write(m["text"])

    st.session_state.history.append(
        {"question": question, "answer": answer, "sources": relevant}
    )