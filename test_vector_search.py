from app.document_processor import process_document
from app.text_chunker import chunk_documents
from app.embedding_generator import(
    load_embedding_model,
    generate_embeddings
)
from app.vector_store import(
    build_vector_store,
    search_vector_store
)

file_path = "data/uploads/mytest.pdf"

documents = process_document(file_path)

print(f"\nExtracted {len(documents)} document pages.")


chunks = chunk_documents(
    documents,
    chunk_size=300,
    chunk_overlap=75
)
print(f"Created{len(chunks)} chunks.")


model = load_embedding_model()

embeddings = generate_embeddings(chunks, model)

print(f"Embedding shape: {embeddings.shape}")

index = build_vector_store(chunks, embeddings)

print(f"FAISS index contains {index.ntotal}vectors.")


query = input("\n Ask a question about your document: ")

query_embedding = model.encode(
    [query],
    convert_to_numpy=True,
    normalize_embeddings=True
)

results = search_vector_store(
    query_embedding,
    index,
    chunks,
    top_k=5
)

print("\n--- SEARCH RESULTS---")

for result in results:
    print(f"\nChunk ID: {result['chunk_id']}")
    print(f"Page Number: {result['page_number']}")
    print(f"Similarity Score: {result['score']:.4f}")
    print(f"Text: {result['text']}")
    print("-" * 60)