import json
import sys
from pathlib import Path

from rag.chunker import split_into_chunks
from rag.pdf_reader import read_pdf
from rag.vector_store import build_index, load_model, search

PDF_PATH = "data/test.pdf"
QUESTIONS_PATH = sys.argv[1] if len(sys.argv) > 1 else "tests/test_questions.json"
CHUNK_SIZE, OVERLAP, CUTOFF, TOP_K = 100, 20, 0.40, 4

model = load_model()
pages = read_pdf(Path(PDF_PATH).read_bytes(), Path(PDF_PATH).name)
collection = build_index(model, split_into_chunks(pages, CHUNK_SIZE, OVERLAP))
questions = json.loads(Path(QUESTIONS_PATH).read_text(encoding="utf-8"))

first = top4 = refused = answerable = unanswerable = 0
for q in questions:
    kept = [m for m in search(model, collection, q["question"], TOP_K) if m["score"] >= CUTOFF]
    found = [m["page"] for m in kept]
    if q["page"] is None:
        unanswerable += 1
        refused += not kept
        if kept:
            print(f"  not refused (pages {found}): {q['question']}")
    else:
        answerable += 1
        first += bool(found) and found[0] == q["page"]
        top4 += q["page"] in found
        if q["page"] not in found:
            print(f"  missed, expected {q['page']}, got {found}: {q['question']}")

print(f"\nFile: {QUESTIONS_PATH}")
print(f"Correct page 1st:     {first}/{answerable}")
print(f"Correct page in top4: {top4}/{answerable}")
print(f"Correctly refused:    {refused}/{unanswerable}")