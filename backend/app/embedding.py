from  sentence_transformers import SentenceTransformer,util
import numpy as np
import faiss
import pickle
import os
from dotenv import load_dotenv
from pypdf import PdfReader

from openai import OpenAI
load_dotenv()


def extract_text(filepath):
    reader=PdfReader(filepath)
    pages=[]
    for page_number,page in enumerate(reader.pages):
        text=page.extract_text()
        pages.append({
            "text":text,
            "page":page_number + 1
        })
    return pages
        
        
   
    


def create_chunks(pages,chunk_size=30,overlap=5):
    
    
    chunks=[]
    for page in pages:
        text=page["text"]
        page_number=page["page"]
        words=text.split()
        start=0
        while start<len(words):
            end=start+chunk_size
            chunk=words[start:end]
            chunks.append({
                "text":" ".join(chunk),
                "page":page_number
            })
            start=end-overlap
    return chunks

client=OpenAI(base_url="https://openrouter.ai/api/v1",
              api_key=os.getenv("OPENROUTER_API_KEY"))
model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
# pages = extract_text("documents/java.pdf")
# chunks = create_chunks(pages)
# texts=[chunk["text"] for chunk in chunks]
# embeddings=model.encode(texts)
# embeddings=np.array(embeddings).astype("float32")
# index=faiss.IndexFlatL2(384)
# index.add(embeddings)
# faiss.write_index(index,"documents/java.index")
# with open("documents/chunks.pkl", "wb") as f:
#     pickle.dump(chunks, f)
index = faiss.read_index("documents/java.index")

with open("documents/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

while True:
    
    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break
    questionEmbedding=model.encode([question])
    questionEmbedding=np.array(questionEmbedding).astype("float32")
    k=2
    threshold=2
    distances,indices=index.search(questionEmbedding,k)

    retrieved_chunks = []

    for distance, i in zip(distances[0], indices[0]):
        if distance <= threshold:
            retrieved_chunks.append(chunks[i])

    if not retrieved_chunks:
        print("Answer: I don't have enough information in the provided document.")
        continue

    context = "\n".join(chunk["text"] for chunk in retrieved_chunks)
    
    for chunk in retrieved_chunks:
        print(f"- java.pdf, Page {chunk['page']}")
    prompt = f"""
Answer the question using ONLY the information in the context below.

If the context contains enough information to answer the question,
give the answer and DO NOT say that you don't have enough information.

If the context does NOT contain enough information to answer the question,
reply ONLY with:
"I don't have enough information in the provided document."

Do not use your own knowledge.

Context:
{context}

Question:
{question}

Answer:
"""


    response=client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{
            "role":"user",
            "content":prompt
            
        }]
        
    )
    answer=response.choices[0].message.content
    print("Answer:",answer)
