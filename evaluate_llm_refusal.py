import json
import time
from pathlib import Path

from rag.chunker import split_into_chunks
from rag.generator import generate_answer
from rag.pdf_reader import read_pdf
from rag.vector_store import build_index, load_model, search

PDF_PATH = "data/test.pdf"
CHUNK_SIZE, OVERLAP, CUTOFF, TOP_K = 100, 20, 0.40, 4
FILES = ["tests/test_questions.json", "tests/heldout_questions.json"]

model = load_model()
pages = read_pdf(Path(PDF_PATH).read_bytes(), Path(PDF_PATH).name)
collection = build_index(model, split_into_chunks(pages, CHUNK_SIZE, OVERLAP))

total = by_search = by_llm = 0
for file in FILES:
    for q in json.loads(Path(file).read_text(encoding="utf-8")):
        if q["page"] is not None:
            continue
        total += 1
        kept = [m for m in search(model, collection, q["question"], TOP_K) if m["score"] >= CUTOFF]
        if not kept:
            by_search += 1
            continue
        answer = generate_answer(q["question"], kept)
        refused = "could not find" in answer.lower()
        by_llm += refused
        print(f"\nQ: {q['question']}\nRefused: {refused}\nA: {answer}")
        time.sleep(5)  # avoid hitting free-tier rate limits

print(f"\nOff-topic questions: {total}")
print(f"Refused by search:   {by_search}")
print(f"Refused by the LLM:  {by_llm}")
print(f"Total refused:       {by_search + by_llm}/{total}")