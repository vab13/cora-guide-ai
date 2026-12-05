
import unittest
import numpy as np

from app.vector_store import build_vector_store, search_vector_store


class TestVectorStore(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {
                "chunk_id": 1,
                "page_number": 1,
                "text": "Artificial Intelligence"
            },
            {
                "chunk_id": 2,
                "page_number": 2,
                "text": "Machine Learning"
            }
        ]

        self.embeddings = np.array(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32
        )

        self.index = build_vector_store(
            self.chunks, self.embeddings
        )

    def test_index_creation(self):
        self.assertEqual(self.index.ntotal, 2)

    def test_search_returns_results(self):
        query = np.array([0.9, 0.1], dtype=np.float32)
        results = search_vector_store(
            query, self.index, self.chunks, top_k=1
        )
        self.assertEqual(len(results), 1)

    def test_most_similar_chunk(self):
        query = np.array([0.9, 0.1], dtype=np.float32)
        results = search_vector_store(
            query, self.index, self.chunks, top_k=1
        )
        self.assertEqual(results[0]["chunk_id"], 1)

    def test_page_number_preservation(self):
        query = np.array([0.9, 0.1], dtype=np.float32)
        results = search_vector_store(
            query, self.index, self.chunks, top_k=1
        )
        self.assertEqual(results[0]["page_number"], 1)

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            search_vector_store(
                np.array([1.0, 0.0]),
                self.index,
                self.chunks,
                top_k=0
            )

    def test_mismatched_embeddings(self):
        with self.assertRaises(ValueError):
            build_vector_store(
                self.chunks,
                np.array([[1.0, 0.0]], dtype=np.float32)
            )


if __name__ == "__main__":
    unittest.main()
