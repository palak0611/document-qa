import json
from pathlib import Path

from rag.chunker import split_into_chunks
from rag.pdf_reader import read_pdf
from rag.vector_store import build_index, load_model, search

PDF_PATH = "data/test.pdf"
QUESTIONS_PATH = "tests/test_questions.json"
TOP_K = 4
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
CHUNK_SETTINGS = [(100, 20), (150, 30), (250, 50)]

model = load_model()
pages = read_pdf(Path(PDF_PATH).read_bytes(), Path(PDF_PATH).name)
questions = json.loads(Path(QUESTIONS_PATH).read_text(encoding="utf-8"))

print(f"{'chunk':>6} {'cutoff':>7} {'1st':>6} {'top4':>6} {'refused':>8}")

for size, overlap in CHUNK_SETTINGS:
    collection = build_index(model, split_into_chunks(pages, size, overlap))
    results = [(q, search(model, collection, q["question"], TOP_K)) for q in questions]

    for cutoff in THRESHOLDS:
        first = top4 = refused = answerable = unanswerable = 0
        for q, matches in results:
            kept = [m for m in matches if m["score"] >= cutoff]
            if q["page"] is None:
                unanswerable += 1
                refused += not kept
            else:
                answerable += 1
                found = [m["page"] for m in kept]
                first += bool(found) and found[0] == q["page"]
                top4 += q["page"] in found
        print(f"{size:>6} {cutoff:>7.2f} {first/answerable:>6.0%} "
              f"{top4/answerable:>6.0%} {refused/unanswerable:>8.0%}")

    if size == 150:
        print("\nMissed questions (chunk 150, cutoff 0.30):")
        for q, matches in results:
            if q["page"] is not None:
                found = [m["page"] for m in matches if m["score"] >= 0.30]
                if q["page"] not in found:
                    print(f"  expected page {q['page']}, got {found}: {q['question']}")
        print()