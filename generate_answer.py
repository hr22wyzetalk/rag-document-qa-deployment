
import chromadb
import requests
from sentence_transformers import SentenceTransformer, CrossEncoder

# Load models
print("Loading embedding model...")
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Loading reranking model...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path=".chroma")
collection = client.get_collection(name="employee_handbook")

# Ask a question
question = input("\nAsk a question about the employee handbook: ")

# Convert question into embedding
question_embedding = embedding_model.encode([question])

# Retrieve relevant chunks
results = collection.query(
    query_embeddings=question_embedding.tolist(),
    n_results=3
)

documents = results["documents"][0]

# Rerank retrieved chunks
pairs = [[question, doc] for doc in documents]
scores = reranker.predict(pairs)

ranked_results = sorted(
    zip(scores, documents),
    key=lambda x: x[0],
    reverse=True
)

# Select the best 2 chunks
context = "\n\n".join(
    document for score, document in ranked_results[:2]
)

# Generate answer using Ollama
prompt = f"""
You are an assistant that answers questions using the employee handbook.

Use only the information in the context below.
If the answer is not available in the context, say:
"I could not find this information in the employee handbook."

Context:
{context}

Question:
{question}

Answer:
"""

print("\nGenerating answer...")

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "qwen2.5:3b",
        "prompt": prompt,
        "stream": False
    },
    timeout=180
)

response.raise_for_status()
answer = response.json()["response"]

print("\nAnswer:")
print(answer)

