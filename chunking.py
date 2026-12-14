
import pymupdf

# Open the PDF
doc = pymupdf.open("data/sample.pdf")

# Extract all text
full_text = ""

for page in doc:
    full_text += page.get_text()

doc.close()

# Chunking settings
chunk_size = 500
overlap = 100

chunks = []

start = 0

while start < len(full_text):
    end = start + chunk_size

    chunk = full_text[start:end]
    chunks.append(chunk)

    start += chunk_size - overlap

# Display chunks
for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {i} ---")
    print(chunk)

print(f"\nTotal chunks created: {len(chunks)}")
