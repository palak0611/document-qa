import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"  # if this fails, check the current model names in Google AI Studio

def generate_answer(question, matches):
    context = "\n\n".join(
        f"[Source {i}: {m['file']}, page {m['page']}]\n{m['text']}"
        for i, m in enumerate(matches, start=1)
    )

    prompt = f"""Answer the question using ONLY the sources below.
If the sources do not contain the answer, reply exactly: "I could not find this in the documents."
Mention the source numbers you used, such as [Source 1].

{context}

Question: {question}"""

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return response.text