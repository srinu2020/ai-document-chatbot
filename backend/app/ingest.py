import numpy as np
import faiss
import pickle

from sentence_transformers import SentenceTransformer
from pypdf import PdfReader


def extract_text(filepath):
    reader = PdfReader(filepath)

    pages = []

    for page_number, page in enumerate(reader.pages):

        text = page.extract_text()

        pages.append({
            "text": text,
            "page": page_number + 1
        })

    return pages


def create_chunks(pages, chunk_size=5, overlap=1):

    chunks = []

    for page in pages:

        text = page["text"]
        page_number = page["page"]

        # Split text into paragraphs
        paragraphs = text.split("\n\n")

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            # Split paragraph into sentences
            sentences = paragraph.split(". ")

            start = 0

            while start < len(sentences):

                end = start + chunk_size

                chunk = sentences[start:end]

                chunk_text = ". ".join(chunk)

                chunks.append({
                    "text": chunk_text,
                    "page": page_number
                })

                start = end - overlap

    return chunks


# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Read PDF
pages = extract_text("documents/java.pdf")


# Create chunks
chunks = create_chunks(pages)


# Get only the text
texts = [chunk["text"] for chunk in chunks]


# Create embeddings
embeddings = model.encode(texts)

embeddings = np.array(
    embeddings
).astype("float32")


# Create FAISS index
index = faiss.IndexFlatL2(384)

index.add(embeddings)


# Save FAISS index
faiss.write_index(
    index,
    "documents/java.index"
)


# Save chunks + metadata
with open("documents/chunks.pkl", "wb") as f:

    pickle.dump(chunks, f)


print("Indexing completed!")
print("Number of chunks:", len(chunks))