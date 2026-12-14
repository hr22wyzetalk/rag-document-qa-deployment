
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

# 1. Load embedding model
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Load reranking model
print("Loading reranking model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# 3. Connect to ChromaDB
client = chromadb.PersistentClient(path=".chroma")

collection = client.get_collection(
    name="employee_handbook"
)

# 4. Enter your question
question = "How many paid leaves do employees receive?"

# 5. Convert question into embedding
question_embedding = embedding_model.encode([question])

# 6. Retrieve top 3 chunks
results = collection.query(
    query_embeddings=question_embedding.tolist(),
    n_results=3
)

documents = results["documents"][0]

# 7. Prepare question-document pairs
pairs = [[question, doc] for doc in documents]

# 8. Calculate relevance scores
scores = reranker.predict(pairs)

# 9. Sort results by score
ranked_results = sorted(
    zip(scores, documents),
    key=lambda x: x[0],
    reverse=True
)

# 10. Display reranked results
print("\nQuestion:", question)
print("\nReranked Results:\n")

for i, (score, document) in enumerate(ranked_results, start=1):
    print(f"\n--- Result {i} | Score: {score:.4f} ---")
    print(document)
