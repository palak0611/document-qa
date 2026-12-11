def split_into_chunks(pages, chunk_size=150, overlap=30):
    chunks = []
    step = chunk_size - overlap

    for page in pages:
        words = page["text"].split()
        for start in range(0, len(words), step):
            chunks.append({
                "file": page["file"],
                "page": page["page"],
                "text": " ".join(words[start:start + chunk_size]),
            })
            if start + chunk_size >= len(words):
                break

    return chunks