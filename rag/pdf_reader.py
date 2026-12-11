import pymupdf

def read_pdf(file_bytes, file_name):
    pages = []
    with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                pages.append({"file": file_name, "page": number, "text": text})
    return pages