
from app.document_processor import process_document
from app.text_chunker import chunk_documents

from app.embedding_generator import (
    load_embedding_model,
    generate_embeddings
)


# Step 1: Extract PDF text
documents = process_document("data/uploads/sample.pdf")


# Step 2: Generate chunks
chunks = chunk_documents(
    documents,
    chunk_size=80,
    chunk_overlap=20
)


# Step 3: Load embedding model
print("\nLoading embedding model...")

model = load_embedding_model()


# Step 4: Generate embeddings
print("\nGenerating embeddings...")

embeddings = generate_embeddings(chunks, model)


# Step 5: Display results
print("\n========== EMBEDDING RESULTS ==========")

print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Data type:", embeddings.dtype)

for i, embedding in enumerate(embeddings):

    print("\nChunk ID:", chunks[i]["chunk_id"])
    print("Page:", chunks[i]["page_number"])
    print("Vector dimensions:", len(embedding))
    print("First 5 values:", embedding[:5])
