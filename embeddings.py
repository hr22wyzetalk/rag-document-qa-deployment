
import pymupdf
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Read PDF
doc = pymupdf.open("data/sample.pdf")

full_text = ""

for page in doc:
    full_text += page.get_text()

doc.close()

# 2. Create chunks
chunk_size = 500
overlap = 100
chunks = []

start = 0

while start < len(full_text):
    end = start + chunk_size
    chunk = full_text[start:end]
    chunks.append(chunk)
    start += chunk_size - overlap

print("Total chunks:", len(chunks))

# 3. Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 4. Convert chunks into embeddings
embeddings = model.encode(chunks)

print("Embeddings created!")
print("Embedding dimensions:", embeddings.shape)

# 5. Create ChromaDB database
client = chromadb.PersistentClient(path=".chroma")

collection = client.get_or_create_collection(
    name="employee_handbook"
)

# 6. Store chunks and embeddings
collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings.tolist()
)

print("Chunks stored in ChromaDB!")
print("Total stored documents:", collection.count())
