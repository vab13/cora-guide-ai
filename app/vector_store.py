import faiss
import numpy as np

def build_vector_store(chunks, embeddings):

    if not chunks:
        raise ValueError("No chunks provided.")


    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim !=2:
        raise ValueError("Embeddings must be a 2D array.")

    if len(chunks) !=embeddings.shape[0]:
        raise ValueError(
            "Number of chunks must match number of embeddings."
        )

    if embeddings.shape[1] == 0:
        raise ValueError("Embedding dimensions cannot be zero")

    vectors = embeddings.copy()
    faiss.normalize_L2(vectors)


    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(vectors)
    return index

def search_vector_store(query_embedding, index, chunks, top_k=3):

    if top_k <=0:
        raise ValueError("top_k must be greater than zero.")

    if len(chunks) != index.ntotal:
        raise ValueError(
            "Number of chunks must match the indexed vectors."
        )

    if index.ntotal == 0:
        return[]

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    
    if query_embedding.ndim !=2 or query_embedding.shape[0] !=1:
        raise ValueError("Query embedding must contain exactly one vector.")

    if query_embedding.shape[1] !=index.d:
        raise ValueError("Query embedding dimension does not match index.")

    query_embedding = query_embedding.copy()
    faiss.normalize_L2(query_embedding)

    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_embedding, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = chunks[int(idx)]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "page_number": chunk["page_number"],
            "text": chunk["text"],
            "score": float(score)
        })
    return results