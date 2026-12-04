import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model():

    model = SentenceTransformer(MODEL_NAME)

    return model

def generate_embeddings(chunks, model):

    if not chunks:
        return np.empty ((0, 384), dtype=np.float32)


    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = embeddings.astype(np.float32)

    return embeddings