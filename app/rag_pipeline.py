
# --------------------------------------------------
# IMPORTS
# --------------------------------------------------

from app.document_processor import process_document
from app.text_chunker import chunk_documents

from app.image_processor import (
    load_ocr_reader,
    extract_image_text
)

from app.embedding_generator import (
    load_embedding_model,
    generate_embeddings
)

from app.vector_store import (
    build_vector_store,
    search_vector_store
)

from app.llm_generator import generate_answer


# --------------------------------------------------
# DOCUMENT MODE: PDF AND DOCX
# --------------------------------------------------

def initialize_rag(file_path):

    # Extract document text
    documents = process_document(file_path)

    if not documents:
        raise ValueError("No text could be extracted from the document.")

    # Create text chunks
    chunks = chunk_documents(
        documents,
        chunk_size=300,
        chunk_overlap=75
    )

    if not chunks:
        raise ValueError("Unable to create document chunks.")

    # Generate embeddings
    model = load_embedding_model()

    embeddings = generate_embeddings(
        chunks,
        model
    )

    # Build FAISS vector store
    index = build_vector_store(
        chunks,
        embeddings
    )

    return {
        "documents": documents,
        "chunks": chunks,
        "model": model,
        "index": index
    }


# --------------------------------------------------
# IMAGE MODE: SINGLE IMAGE
# --------------------------------------------------

def initialize_image_rag(image_path):

    # Load OCR reader
    reader = load_ocr_reader()

    # Extract text from image
    documents = extract_image_text(
        image_path,
        reader
    )

    if not documents:
        raise ValueError("No readable text found in the image.")

    # Create chunks
    chunks = chunk_documents(
        documents,
        chunk_size=300,
        chunk_overlap=75
    )

    if not chunks:
        raise ValueError("Unable to create image text chunks.")

    # Generate embeddings
    model = load_embedding_model()

    embeddings = generate_embeddings(
        chunks,
        model
    )

    # Build FAISS vector store
    index = build_vector_store(
        chunks,
        embeddings
    )

    return {
        "documents": documents,
        "chunks": chunks,
        "model": model,
        "index": index
    }


# --------------------------------------------------
# CAMERA MODE: MULTIPLE IMAGES
# --------------------------------------------------

def initialize_camera_rag(image_paths):

    if not image_paths:
        raise ValueError("No camera images were provided.")

    # Load OCR reader only once
    reader = load_ocr_reader()

    documents = []

    # Process every captured image
    for page_number, image_path in enumerate(
        image_paths,
        start=1
    ):

        image_documents = extract_image_text(
            image_path,
            reader
        )

        for document in image_documents:

            documents.append({
                "page_number": page_number,
                "text": document["text"]
            })

    if not documents:
        raise ValueError("No readable text found in captured images.")

    # Create chunks from all captured pages
    chunks = chunk_documents(
        documents,
        chunk_size=300,
        chunk_overlap=75
    )

    if not chunks:
        raise ValueError("Unable to create chunks from captured pages.")

    # Generate embeddings
    model = load_embedding_model()

    embeddings = generate_embeddings(
        chunks,
        model
    )

    # Build FAISS vector store
    index = build_vector_store(
        chunks,
        embeddings
    )

    return {
        "documents": documents,
        "chunks": chunks,
        "model": model,
        "index": index
    }


# --------------------------------------------------
# COMMON QUESTION-ANSWERING FUNCTION
# --------------------------------------------------

def ask_question(question, rag_data):

    model = rag_data["model"]
    index = rag_data["index"]
    chunks = rag_data["chunks"]

    if not question.strip():
        return "Please enter a valid question."

    # Generate embedding for the question
    query_embedding = generate_embeddings(
        [{"text": question}],
        model
    )[0]

    # Retrieve relevant chunks
    retrieved_chunks = search_vector_store(
        query_embedding,
        index,
        chunks,
        top_k=10
    )

    if not retrieved_chunks:
        return "No relevant information was found in the provided content."

    # Create lookup for all chunks
    chunk_lookup = {
        (chunk["page_number"], chunk["chunk_id"]): chunk
        for chunk in chunks
    }

    # Expand retrieved chunks with neighboring chunks
    expanded_chunks = {}

    for chunk in retrieved_chunks:

        page_number = chunk["page_number"]
        chunk_id = chunk["chunk_id"]

        for neighbor_id in range(
            max(0, chunk_id - 1),
            chunk_id + 2
        ):

            key = (page_number, neighbor_id)

            if key in chunk_lookup:
                expanded_chunks[key] = chunk_lookup[key]

    # Sort chunks by page and chunk order
    selected_chunks = sorted(
        expanded_chunks.values(),
        key=lambda item: (
            item["page_number"],
            item["chunk_id"]
        )
    )

    # Prepare context for the LLM
    context_parts = []

    for chunk in selected_chunks:

        page_number = chunk["page_number"]

        context_parts.append(
            f"[Page {page_number}]\n{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    # Generate final answer
    answer = generate_answer(
        question,
        context
    )

    return answer
