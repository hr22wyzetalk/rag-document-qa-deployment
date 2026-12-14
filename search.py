
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Connect to the existing ChromaDB database
client = chromadb.PersistentClient(path=".chroma")

collection = client.get_or_create_collection(
    name="employee_handbook"
)

# 3. Ask a question
question = "How many paid leaves do employees receive?"

# 4. Convert question into an embedding
question_embedding = model.encode([question])

# 5. Search for the most relevant chunks
results = collection.query(
    query_embeddings=question_embedding.tolist(),
    n_results=3
)

# 6. Display the results
print("\nYour Question:", question)
print("\nRelevant Information:\n")

for i, document in enumerate(results["documents"][0], start=1):
    print(f"\n--- Result {i} ---")
    print(document)
