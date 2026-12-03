
import unittest

from app.text_chunker import chunk_documents


class TestTextChunker(unittest.TestCase):

    def setUp(self):

        self.documents = [
            {
                "page_number": 1,
                "text": "Machine Learning is a field of AI. " * 30
            }
        ]

    def test_chunk_creation(self):

        chunks = chunk_documents(
            self.documents,
            chunk_size=200,
            chunk_overlap=50
        )

        self.assertGreater(len(chunks), 1)

    def test_page_number_preservation(self):

        chunks = chunk_documents(self.documents)

        for chunk in chunks:
            self.assertEqual(chunk["page_number"], 1)

    def test_chunk_ids(self):

        chunks = chunk_documents(self.documents)

        ids = [chunk["chunk_id"] for chunk in chunks]

        self.assertEqual(ids, list(range(1, len(chunks) + 1)))

    def test_invalid_chunk_size(self):

        with self.assertRaises(ValueError):
            chunk_documents(self.documents, chunk_size=0)

    def test_invalid_overlap(self):

        with self.assertRaises(ValueError):
            chunk_documents(
                self.documents,
                chunk_size=100,
                chunk_overlap=100
            )


if __name__ == "__main__":
    unittest.main()
