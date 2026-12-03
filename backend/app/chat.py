import numpy as np
import faiss
import pickle
import os

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from openai import OpenAI


load_dotenv()


# OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)


# Embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Load FAISS index
index = faiss.read_index(
    "documents/java.index"
)


# Load chunks
with open("documents/chunks.pkl", "rb") as f:

    chunks = pickle.load(f)


while True:

    question = input("\nYou: ")


    if question.lower() == "exit":

        print("Goodbye!")

        break


    # Question → embedding
    question_embedding = model.encode(
        [question]
    )

    question_embedding = np.array(
        question_embedding
    ).astype("float32")


    # Search
    k = 2
    threshold = 2

    distances, indices = index.search(
        question_embedding,
        k
    )


    # Retrieve chunks
    retrieved_chunks = []

    for distance, i in zip(
        distances[0],
        indices[0]
    ):

        if distance <= threshold:

            retrieved_chunks.append(
                chunks[i]
            )


    # Nothing relevant
    if not retrieved_chunks:

        print(
            "Answer: I don't have enough information "
            "in the provided document."
        )

        continue


    # Build context
    context = "\n".join(
        chunk["text"]
        for chunk in retrieved_chunks
    )

    print("\nRetrieved Context:")
    print(context)


    # Sources
    print("\nSources:")

    for chunk in retrieved_chunks:

        print(
            f"- java.pdf, Page {chunk['page']}"
        )


    # Prompt
    prompt = f"""
Answer the question using ONLY the information
in the context below.

If the context contains enough information to
answer the question, give the answer.

If the context does NOT contain enough information
to answer the question, reply ONLY with:

"I don't have enough information in the provided document."

Do not use your own knowledge.

Context:
{context}

Question:
{question}

Answer:
"""


    # LLM
    response = client.chat.completions.create(

        model="openai/gpt-4o-mini",

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )


    answer = response.choices[0].message.content


    print("\nAnswer:", answer)