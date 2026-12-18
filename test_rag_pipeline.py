
from app.document_processor import process_document
from app.text_chunker import chunk_documents
from app.embedding_generator import load_embedding_model, generate_embeddings
from app.vector_store import build_vector_store, search_vector_store
from app.llm_generator import generate_answer


# STEP 1: Load the PDF
file_path = "data/uploads/mytest.pdf"

print("\nLoading document...")

documents = process_document(file_path)

print("Pages extracted:", len(documents))


# STEP 2: Create chunks
print("\nCreating chunks...")

chunks = chunk_documents(
    documents,
    chunk_size=300,
    chunk_overlap=75
)

print("Total chunks:", len(chunks))


# STEP 3: Generate embeddings
print("\nLoading embedding model...")

model = load_embedding_model()

print("\nGenerating embeddings...")

embeddings = generate_embeddings(chunks, model)

print("Embedding shape:", embeddings.shape)


# STEP 4: Build FAISS vector store
print("\nBuilding FAISS index...")

index = build_vector_store(chunks, embeddings)

print("FAISS index contains:", index.ntotal, "vectors")


# STEP 5: Start question-answering loop
print("\nCORA GUIDE IS READY!")

while True:

    question = input(
        "\nAsk a question about your PDF (or type 'exit'): "
    ).strip()

    if question.lower() == "exit":
        print("Closing Cora Guide...")
        break

    if not question:
        print("Please enter a question.")
        continue


    # STEP 6: Convert question into embedding
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )


    # STEP 7: Debug Chunk 45 ranking
    all_scores, all_indices = index.search(
        query_embedding.astype("float32"),
        index.ntotal
    )

    chunk_45_found = False

    for rank, (score, idx) in enumerate(
        zip(all_scores[0], all_indices[0]),
        start=1
    ):

        retrieved_chunk = chunks[int(idx)]

        if retrieved_chunk["chunk_id"] == 45:

            print("\n--- CHUNK 45 RANKING ---")
            print("Rank:", rank)
            print("Similarity:", float(score))
            print("Text:", retrieved_chunk["text"])

            chunk_45_found = True
            break

    if not chunk_45_found:
        print("\nChunk 45 was not found in the FAISS index.")


    # STEP 8: Retrieve top 10 relevant passages
    results = search_vector_store(
        query_embedding,
        index,
        chunks,
        top_k=10
    )

    print("\nNumber of retrieved passages:", len(results))

    if not results:
        print("No relevant passages found.")
        continue


    # STEP 9: Display retrieved passages
    print("\n--- RETRIEVED PASSAGES ---")

    for result in results:

        print(f"\nPage: {result['page_number']}")
        print(f"Chunk: {result['chunk_id']}")
        print(f"Similarity: {result['score']:.4f}")
        print(result["text"])


    # STEP 10: Expand retrieved context with neighbouring chunks

    chunk_lookup = {
        (chunk["page_number"], chunk["chunk_id"]): chunk
        for chunk in chunks
    }

    expanded_chunks = {}

    for result in results:

        page = result["page_number"]
        chunk_id = result["chunk_id"]

        # Include the retrieved chunk and its neighbours
        for neighbour_id in range(chunk_id - 1, chunk_id + 2):

            key = (page, neighbour_id)

            if key in chunk_lookup:
                expanded_chunks[key] = chunk_lookup[key]


    # Sort chunks in document order
    ordered_chunks = sorted(
        expanded_chunks.values(),
        key=lambda chunk: chunk["chunk_id"]
    )

    print("\n--- EXPANDED CONTEXT ---")

    for chunk in ordered_chunks:

        print(
            f"\nPage {chunk['page_number']} "
            f"(Chunk {chunk['chunk_id']}):"
        )

        print(chunk["text"])


    # Prepare context for Gemini
    context = "\n\n".join(
        f"Page {chunk['page_number']} "
        f"(Chunk {chunk['chunk_id']}):\n"
        f"{chunk['text']}"
        for chunk in ordered_chunks
    )


    # STEP 11: Generate answer using Gemini
    try:

        answer = generate_answer(question, context)

        print("\n--- CORA GUIDE ANSWER ---\n")
        print(answer)

    except Exception as error:

        print("\nGemini API Error:", error)
        print("Please try asking your question again.")
