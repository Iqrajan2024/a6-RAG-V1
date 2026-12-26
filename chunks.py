from pathlib import Path
from pypdf import PdfReader
import json

DOCS_DIR = Path(__file__).parent / "docs"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


# LOAD DOCUMENTS

def load_documents():

    documents = []

    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            f"Documents directory not found: {DOCS_DIR}"
        )

    # Process PDF, Markdown and text files.
    for path in sorted(DOCS_DIR.iterdir()):

        if path.suffix.lower() == ".pdf":

            reader = PdfReader(str(path))

            # Extract text from each PDF page.
            for page_number, page in enumerate(reader.pages, start=1):

                text = page.extract_text() or ""
                text = text.strip()

                if text:
                    documents.append({
                        "source": f"{path.name} p{page_number}",
                        "text": text
                    })

        elif path.suffix.lower() in [".md", ".txt"]:

            text = path.read_text(
                encoding="utf-8"
            ).strip()

            if text:
                documents.append({
                    "source": path.name,
                    "text": text
                })

    if not documents:
        raise ValueError(
            "No readable documents were loaded from the docs directory."
        )

    print(f"Document records loaded: {len(documents)}")

    return documents


# SPLIT DOCUMENTS INTO CHUNKS

def chunk(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):

    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []

    start = 0

    while start < len(text):

        piece = text[start:start + size]

        if piece.strip():
            chunks.append(piece.strip())

        start += size - overlap

    return chunks


# CREATE CHUNK RECORDS

def create_chunks():

    documents = load_documents()

    print("\nSTEP 2: GENERATING CHUNKS")
    print("-" * 60)

    records = []

    for document in documents:

        source = document["source"]
        text = document["text"]

        text_chunks = chunk(
            text,
            size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )

        for j, text_chunk in enumerate(text_chunks):

            record = {
                "id": f"{source}#{j}",
                "source": source,
                "text": text_chunk
            }

            records.append(record)

    if not records:
        raise ValueError("No chunks were generated.")

    print(f"Total chunks generated: {len(records)}")

    # Save chunks for retrieval and evaluation
    output_file = Path(__file__).parent / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4, ensure_ascii=False)

    print(f"\nChunks saved successfully to: {output_file}")

    return records


# TEST CHUNK GENERATION

if __name__ == "__main__":

    records = create_chunks()

    for record in records:

        print(
            record["id"],
            "|",
            record["text"][:70]
        )

   
    print(f"Total chunks: {len(records)}")